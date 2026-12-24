"""A MoE router loads as its checkpoint stores it, quantized or in 16 bits.

A router built in the other form skips the checkpoint's tensors or reads FP8
codes as plain numbers, and the server answers garbage without an error.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.interns1 import InternS1ForConditionalGeneration
from sglang.srt.models.internvl import InternVLChatModel
from sglang.srt.models.mixtral import MixtralForCausalLM
from sglang.srt.models.mllama4 import Llama4ForConditionalGeneration
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

EXPERTS, HIDDEN = 2, 32

TINY_MOE = dict(
    vocab_size=64,
    hidden_size=HIDDEN,
    intermediate_size=32,
    moe_intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=8,
    num_experts=EXPERTS,
    num_local_experts=EXPERTS,
    num_experts_per_tok=1,
    max_position_embeddings=64,
    tie_word_embeddings=False,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
QWEN3_MOE = dict(
    TINY_MOE, model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"]
)
VISION = dict(
    hidden_size=32,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=4,
    norm_type="layer_norm",
    dropout=0.0,
    drop_path_rate=0.0,
    initializer_factor=0.1,
)
# The modality flags ModelConfig sets on a multimodal model's config.
TEXT_ONLY = dict(language_model_only=True, encoder_only=False, language_only=False)

GATE = "model.layers.0.mlp.gate"

# model class: (config.json, module path of the router, its checkpoint path)
MODELS = {
    Qwen3MoeForCausalLM: (QWEN3_MOE, GATE, GATE),
    Qwen3VLMoeForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="qwen3_vl_moe", text_config=TINY_MOE),
        GATE,
        "model.language_model.layers.0.mlp.gate",
    ),
    Qwen3OmniMoeForConditionalGeneration: (
        dict(
            TEXT_ONLY,
            model_type="qwen3_omni_moe",
            thinker_config=dict(
                text_config=TINY_MOE,
                audio_config=dict(
                    d_model=32,
                    encoder_layers=1,
                    encoder_attention_heads=4,
                    encoder_ffn_dim=32,
                    output_dim=32,
                ),
                vision_config=dict(
                    depth=1,
                    hidden_size=32,
                    intermediate_size=32,
                    num_heads=4,
                    out_hidden_size=32,
                    deepstack_visual_indexes=[],
                ),
            ),
        ),
        f"thinker.{GATE}",
        f"thinker.{GATE}",
    ),
    InternVLChatModel: (
        dict(
            TEXT_ONLY,
            model_type="internvl_chat",
            llm_config=QWEN3_MOE,
            vision_config=dict(VISION, image_size=28, patch_size=14),
        ),
        f"language_model.{GATE}",
        f"language_model.{GATE}",
    ),
    InternS1ForConditionalGeneration: (
        dict(
            TEXT_ONLY,
            model_type="internvl",
            text_config=QWEN3_MOE,
            vision_config=dict(VISION, image_size=[28, 28], patch_size=[14, 14]),
        ),
        f"language_model.{GATE}",
        "model.language_model.layers.0.mlp.gate",
    ),
    MixtralForCausalLM: (
        dict(TINY_MOE, model_type="mixtral"),
        "model.layers.0.block_sparse_moe.gate",
        "model.layers.0.block_sparse_moe.gate",
    ),
    Llama4ForConditionalGeneration: (
        dict(
            TEXT_ONLY,
            model_type="llama4",
            text_config=dict(TINY_MOE, intermediate_size_mlp=32, moe_layers=[0]),
        ),
        "language_model.model.layers.0.feed_forward.router",
        "language_model.model.layers.0.feed_forward.router",
    ),
}

FP8 = dict(num_bits=8, type="float", symmetric=True)
INT4 = dict(num_bits=4, type="int", symmetric=True)

# Two compressed-tensors formats that quantize every Linear, the router included:
# (format, scheme of a config group, tensors the checkpoint has for a router)
FORMATS = {
    "FP8": (
        "float-quantized",
        dict(
            weights=dict(FP8, strategy="channel", dynamic=False),
            input_activations=dict(FP8, strategy="token", dynamic=True),
        ),
        {
            "weight": torch.linspace(-1, 1, EXPERTS * HIDDEN)
            .view(EXPERTS, HIDDEN)
            .to(torch.float8_e4m3fn),
            "weight_scale": torch.tensor([[0.5], [0.25]]),
        },
    ),
    "W4A16": (
        "pack-quantized",
        dict(
            weights=dict(INT4, strategy="group", group_size=HIDDEN, dynamic=False),
            input_activations=None,
        ),
        {
            "weight_packed": torch.arange(
                EXPERTS * HIDDEN // 8, dtype=torch.int32
            ).view(EXPERTS, HIDDEN // 8),
            "weight_scale": torch.tensor([[0.5], [0.25]]),
        },
    ),
}
ROUTER_BF16 = torch.linspace(-1, 1, EXPERTS * HIDDEN, dtype=torch.bfloat16).view(
    EXPERTS, HIDDEN
)


def compressed_tensors(fmt):
    name, scheme, _ = FORMATS[fmt]
    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": name,
            "config_groups": {"group_0": dict(scheme, targets=["Linear"])},
            "ignore": ["lm_head"],
        }
    )


class TestMoeRouterQuantConfig(CustomTestCase):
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
        # Llama 4 sizes RoPE from the served context, absent from the dummy topology.
        self.enterContext(
            patch(
                "sglang.srt.models.llama4.process_model_config",
                return_value=SimpleNamespace(
                    context_len=TINY_MOE["max_position_embeddings"]
                ),
            )
        )
        self.enterContext(
            patch.object(
                CompressedTensorsConfig, "_check_scheme_supported", return_value=True
            )
        )

    def load_router(self, cls, quant_config, tensors):
        """The model's router after it loads the router's checkpoint tensors."""
        config, router_path, ckpt_path = MODELS[cls]
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "config.json").write_text(json.dumps(config))
            hf_config = get_config(path, trust_remote_code=False)
        with set_default_torch_dtype(torch.bfloat16):
            model = cls(config=hf_config, quant_config=quant_config)
        model.load_weights([(f"{ckpt_path}.{k}", v) for k, v in tensors.items()])
        return model.get_submodule(router_path)

    def assert_router_in_bf16(self, router):
        router.quant_method.process_weights_after_loading(router)
        self.assertEqual(set(dict(router.named_parameters())), {"weight"})
        torch.testing.assert_close(router.weight.data, ROUTER_BF16, rtol=0, atol=0)

    def test_quantized_router_gets_its_codes_and_scales(self):
        for cls in MODELS:
            for fmt, (_, _, tensors) in FORMATS.items():
                with self.subTest(model=cls.__name__, format=fmt):
                    router = self.load_router(cls, compressed_tensors(fmt), tensors)
                    for name, stored in tensors.items():
                        loaded = router.get_parameter(name).data
                        torch.testing.assert_close(
                            loaded.float(), stored.float(), rtol=0, atol=0
                        )

    def test_router_stored_in_bf16_under_a_config_that_quantizes_it(self):
        for cls in MODELS:
            for fmt in FORMATS:
                with self.subTest(model=cls.__name__, format=fmt):
                    self.assert_router_in_bf16(
                        self.load_router(
                            cls, compressed_tensors(fmt), {"weight": ROUTER_BF16}
                        )
                    )

    def test_fp8_quantization_at_load_leaves_the_router_in_bf16(self):
        for cls in MODELS:
            with self.subTest(model=cls.__name__):
                self.assert_router_in_bf16(
                    self.load_router(cls, Fp8Config(), {"weight": ROUTER_BF16})
                )


if __name__ == "__main__":
    unittest.main()
