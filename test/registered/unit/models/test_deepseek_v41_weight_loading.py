# SPDX-License-Identifier: Apache-2.0
"""The weight layouts of DeepSeek V4.1 and its draft load what ``load_weights`` does.

The files have the released checkpoint's names, dtypes and block sizes.
"""

import contextlib
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelConfig  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.model_loader.weight_layout import Experts, experts  # noqa: E402
from sglang.srt.models import deepseek_v4  # noqa: E402
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM  # noqa: E402
from sglang.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DeepseekV4ForCausalLMDSpark,
)
from sglang.srt.runtime_context import get_schedule  # noqa: E402
from sglang.test.weight_layout_utils import (  # noqa: E402
    WeightLayoutTestCase,
    one_rank,
    random_checkpoint,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

LAYERS, EXPERTS, STAGES, STAGE_EXPERTS = 4, 4, 3, 2
VOCAB, HIDDEN, EXPERT_HIDDEN, HEADS, HEAD_DIM = 128, 128, 64, 4, 32
Q_RANK, O_RANK, O_GROUPS, STREAMS, MARKOV_RANK = 64, 32, 4, 4, 32
RATIOS = [0, 2, 2, 1, 0, 0, 0]
INDEX_LAYERS, INDEX_HEADS, INDEX_DIM = [1, 3], 2, 32
# ENGRAM_ROWS is the sum of the hash primes that EngramLayout picks for this config.
ENGRAM_LAYER, ENGRAM_ROWS, ENGRAM_HEADS, ENGRAM_DIM, NGRAM = 1, 384, 2, 64, 4
VISION, VISION_MLP, PATCH, DOWNSAMPLE = 32, 64, 14, 3

CONFIG = {
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "dtype": "bfloat16",
    "image_token_id": 120,
    "quantization_config": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    },
    "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": EXPERT_HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "qk_rope_head_dim": 16,
        "q_lora_rank": Q_RANK,
        "o_lora_rank": O_RANK,
        "o_groups": O_GROUPS,
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "tie_word_embeddings": False,
        "max_position_embeddings": 1024,
        "rope_theta": 10000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 64,
        },
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 128,
        "compress_ratios": RATIOS,
        "compress_rope_theta": 160000,
        "kv_source_layer_ids": INDEX_LAYERS,
        "index_source_layer_ids": INDEX_LAYERS,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_DIM,
        "index_topk": 8,
        "hc_mult": STREAMS,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": [ENGRAM_LAYER],
        "engram_num_embeddings": [ENGRAM_ROWS],
        "engram_max_ngram_size": NGRAM,
        "engram_vocab_size": 50,
        "engram_n_heads": ENGRAM_HEADS,
        "engram_head_dim": ENGRAM_DIM,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 64,
        "num_nextn_predict_layers": STAGES,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 127,
        "dspark_target_layer_ids": [1, 2, 3],
        "dspark_markov_rank": MARKOV_RANK,
        "dspark_n_routed_experts": STAGE_EXPERTS,
        "dspark_num_experts_per_tok": 1,
    },
    "vision_config": {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 2,
        "hidden_size": VISION,
        "num_attention_heads": 2,
        "intermediate_size": VISION_MLP,
        "patch_size": PATCH,
        "rope_theta": 10000,
        "downsample_ratio": DOWNSAMPLE,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
}


def _fp32(*shape):
    return shape, torch.float32


def _fp8(rows, columns, block_rows=32):
    scale = (rows // block_rows, columns // 32), torch.float8_e8m0fnu
    return {"weight": ((rows, columns), torch.float8_e4m3fn), "scale": scale}


def _fp4(rows, columns):
    # Two values in each byte.
    scale = (rows, columns // 32), torch.float8_e8m0fnu
    return {"weight": ((rows, columns // 2), torch.int8), "scale": scale}


def _projections(kind):
    return {
        "w1": kind(EXPERT_HIDDEN, HIDDEN),
        "w2": kind(HIDDEN, EXPERT_HIDDEN),
        "w3": kind(EXPERT_HIDDEN, HIDDEN),
    }


def _layers(prefix, experts):
    maps = STREAMS * (STREAMS + 2)
    shapes = {
        f"{prefix}.attn": {
            "attn_sink": _fp32(HEADS),
            "q_norm.weight": (Q_RANK,),
            "kv_norm.weight": (HEAD_DIM,),
            "wq_a": _fp8(Q_RANK, HIDDEN),
            "wkv": _fp8(HEAD_DIM, HIDDEN),
            "wq_b": _fp8(HEADS * HEAD_DIM, Q_RANK),
            "wo_a": _fp8(O_GROUPS * O_RANK, HEADS * HEAD_DIM // O_GROUPS),
            "wo_b": _fp8(HIDDEN, O_GROUPS * O_RANK),
        },
        f"{prefix}.ffn.gate": {
            "weight": (experts, HIDDEN),
            "bias": _fp32(experts),
            "bias_vl": _fp32(experts),
        },
        f"{prefix}.ffn.shared_experts": _projections(_fp8),
        f"{prefix}.ffn.experts.{{0-{experts - 1}}}": _projections(_fp4),
    }
    for part in ("attn", "ffn"):
        shapes[f"{prefix}.{part}_norm.weight"] = (HIDDEN,)
        shapes[f"{prefix}.hc_{part}_fn"] = _fp32(maps, STREAMS * HIDDEN)
        shapes[f"{prefix}.hc_{part}_base"] = _fp32(maps)
        shapes[f"{prefix}.hc_{part}_scale"] = _fp32(3)
    return shapes


INDEX = {
    "compressor.norm.weight": (HEAD_DIM,),
    "compressor.wkv.weight": (HEAD_DIM, HIDDEN),
    "indexer.wk.weight": (INDEX_DIM, HEAD_DIM),
    "indexer.k_norm.weight": (INDEX_DIM,),
    "indexer.wq_b": _fp8(INDEX_HEADS * INDEX_DIM, Q_RANK),
    "indexer.weights_proj.weight": (INDEX_HEADS, HIDDEN),
}
TARGET = {
    "embed.weight": (VOCAB, HIDDEN),
    **_layers(f"layers.{{0-{LAYERS - 1}}}", EXPERTS),
    "layers.1.attn": {**INDEX, "compressor.wgate.weight": (HEAD_DIM, HIDDEN)},
    "layers.3.attn": INDEX,
    f"layers.{ENGRAM_LAYER}.engram": {
        "embed": _fp8(ENGRAM_ROWS, ENGRAM_DIM, block_rows=1),
        "wkv": _fp8((STREAMS + 1) * HIDDEN, ENGRAM_HEADS * (NGRAM - 1) * ENGRAM_DIM),
        "q_weight": (STREAMS, HIDDEN),
        "k_weight": (STREAMS, HIDDEN),
    },
    "norm.weight": (HIDDEN,),
    "head.weight": (VOCAB, HIDDEN),
    "vision.blocks.{0-1}": {
        "attn.wqkv": {"weight": (3 * VISION, VISION), "bias": (3 * VISION,)},
        "attn.wo": {"weight": (VISION, VISION), "bias": (VISION,)},
        "mlp.w1.weight": (2 * VISION_MLP, VISION),
        "mlp.w2.weight": (VISION, VISION_MLP),
        "norm1.weight": (VISION,),
        "norm2.weight": (VISION,),
    },
    "vision.norm.weight": (VISION,),
    "vision.patch_embed.proj": {"weight": (VISION, 3 * PATCH**2), "bias": (VISION,)},
    "aligner.w1": {"weight": (HIDDEN, DOWNSAMPLE**2 * VISION), "bias": (HIDDEN,)},
    "aligner.w2": {"weight": (HIDDEN, HIDDEN), "bias": (HIDDEN,)},
    "image_start": (HIDDEN,),
    "image_end": (HIDDEN,),
    "image_newline": (HIDDEN,),
}
DRAFT = {
    **_layers(f"mtp.{{0-{STAGES - 1}}}", STAGE_EXPERTS),
    "mtp.0.main_proj": _fp8(HIDDEN, 3 * HIDDEN),
    "mtp.0.main_norm.weight": (HIDDEN,),
    "mtp.2.norm.weight": (HIDDEN,),
    "mtp.2.markov_head.embed.weight": (VOCAB, MARKOV_RANK),
    "mtp.2.markov_head.head.weight": (VOCAB, MARKOV_RANK),
    "mtp.2.confidence_head.proj.weight": (1, HIDDEN + MARKOV_RANK),
}


@contextlib.contextmanager
def _server(*, fused_projection=True, fused_compressor=False, **rank):
    with (
        one_rank(ep_size=rank.get("size", 1), **rank),
        get_schedule().override(page_size=1),
        envs.SGLANG_OPT_FUSE_WQA_WKV.override(fused_projection),
        patch(
            "sglang.srt.layers.attention.dsv4.dsv41_sparse."
            "fused_low_ratio_compress_supported",
            return_value=fused_compressor,
        ),
        # On CUDA this asks the other ranks, which do not exist here.
        patch("sglang.srt.layers.engram._tp_in_one_nvlink_domain", lambda: False),
        # Neither writes a weight: one compiles kernels, one reads a tokenizer.
        patch.object(DeepseekV4ForCausalLM, "_prewarm_mhc_kernels"),
        patch.object(deepseek_v4.EngramHasher, "from_config", return_value=None),
    ):
        yield


class TestDeepseekV41WeightLoading(WeightLayoutTestCase):
    def setUp(self):
        super().setUp()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.path / "config.json").write_text(json.dumps(CONFIG))

    def _check(self, model_class, *, file, server, **model_args):
        """Both models are in the same directory, as in the released checkpoint."""
        weight_map = {}
        for name, shapes in (("target", TARGET), ("draft", DRAFT)):
            tensors = random_checkpoint(shapes)
            save_file(tensors, self.path / f"{name}.safetensors")
            weight_map.update(dict.fromkeys(tensors, f"{name}.safetensors"))
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        hook = model_class.post_load_weights
        with (
            _server(**server),
            # NextN overrides this hook, so load_weights has to go through it.
            patch.object(
                model_class, "post_load_weights", autospec=True, side_effect=hook
            ) as called,
        ):
            config = ModelConfig(str(self.path), dtype="bfloat16", **model_args)
            names, files = self.assert_same_weights(model_class, config)
        called.assert_called()
        self.assertEqual(files, {f"{file}.safetensors"})
        # The build that the case names, not a default that the options failed to change.
        for part, fused in (
            (".wq_a.weight", server.get("fused_projection", True)),
            (".shared_experts.down_proj.weight", server.get("fused_shared", False)),
        ):
            self.assertEqual(any(part in name for name in names), not fused, part)

    def test_target(self):
        for server, text_only in (
            (dict(fused_shared=True, fused_compressor=True), False),
            (dict(rank=1, size=2, fused_projection=False), True),
            (dict(stage=1, stages=2), True),
        ):
            with self.subTest(**server):
                self._check(
                    DeepseekV4ForCausalLM,
                    file="target",
                    server=server,
                    language_model_only=text_only,
                )

        def set_up_scales(model, is_nextn):
            # A tensor in its place shows that both loads get here.
            model.scales = torch.ones(1)

        # As on ROCm. The scale setup needs its kernels.
        with (
            self.subTest("wo_a stays FP8"),
            patch.object(deepseek_v4, "wo_a_fp8_gemm_enabled", return_value=True),
            patch.object(
                DeepseekV4ForCausalLM, "_setup_fp8_wo_a_scales", set_up_scales
            ),
        ):
            self._check(
                DeepseekV4ForCausalLM, file="target", server=dict(fused_shared=True)
            )

    def test_draft(self):
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            self._check(
                DeepseekV4ForCausalLMDSpark,
                file="draft",
                # A stage keeps its two projections apart, whatever the option says.
                server=dict(rank=1, size=2, fused_shared=True, fused_projection=False),
                is_draft_model=True,
                speculative_algorithm="DSPARK",
            )

    def test_refuses_what_the_expert_loader_would_hide(self):
        """FusedMoE reports none of these, and leaves zeros or old memory behind."""
        layout = DeepseekV4ForCausalLM.weight_layout
        without_w3 = copy.deepcopy(layout)
        without_w3.weights["model.layers.{layer}.mlp.experts"] = Experts(
            "layers.{layer}.ffn.experts.{expert}",
            shared="layers.{layer}.ffn.shared_experts",
            w1="w1",
            w2="w2",
        )
        weights = random_checkpoint(TARGET)
        expert, shared = "layers.2.ffn.experts.1.w1", "layers.2.ffn.shared_experts.w1"
        scale = f"{shared}.scale"
        short = {f"{expert}.weight": weights[f"{expert}.weight"][1:]}

        def in_every_expert(field, change):
            # All experts agree with each other, so only the build can tell.
            names = [f"layers.2.ffn.experts.{i}.w1.{field}" for i in range(EXPERTS)]
            return {name: change(weights[name]) for name in names}

        for used, changed, left_out, reason in (
            (layout, short, None, "is not .*, as in the experts before it"),
            (
                layout,
                in_every_expert("weight", lambda t: t[:32]),
                None,
                "32 of the 64 intermediate",
            ),
            (layout, in_every_expert("weight", lambda t: t[0]), None, "not a matrix"),
            (
                layout,
                in_every_expert("scale", lambda t: t[:, :1]),
                None,
                "1 along the hidden size, not 4",
            ),
            (
                layout,
                {scale: weights[scale].to(torch.bfloat16)},
                None,
                "only as FP8 .* this weight_scale_inv is torch.bfloat16",
            ),
            (
                layout,
                {f"{shared}.weight": weights[f"{expert}.weight"]},
                None,
                "only as FP8 .* this weight is torch.int8",
            ),
            # The scale is as short as its weight, so the two agree with each other.
            (
                layout,
                {
                    f"{shared}.weight": weights[f"{shared}.weight"][:32],
                    scale: weights[scale][:1],
                },
                None,
                "as FP4, .* 32 of the 64 intermediate",
            ),
            # The checkpoint lacks the same tensors, so no name is missing or left over.
            (without_w3, {}, ".w3.", "the entry names no w3"),
            # The existing loader only warns about a projection that is missing.
            (layout, {}, ".0.attn.wo_a.", "has no layers.0.attn.wo_a.weight"),
        ):
            checkpoint = {
                name: tensor.clone()
                for name, tensor in {**weights, **changed}.items()
                if left_out is None or left_out not in name
            }
            with (
                self.subTest(reason),
                _server(fused_shared=True),
                patch.object(DeepseekV4ForCausalLM, "weight_layout", used),
            ):
                config = ModelConfig(str(self.path), dtype="bfloat16")
                self.assert_refused(DeepseekV4ForCausalLM, config, checkpoint, reason)
        # A slot that no expert goes to, as a build with more slots would have.
        with (
            _server(fused_shared=True),
            patch.object(experts, "_num_routed_experts", return_value=3),
        ):
            config = ModelConfig(str(self.path), dtype="bfloat16")
            fewer = {k: v for k, v in weights.items() if ".experts.3." not in k}
            self.assert_refused(
                DeepseekV4ForCausalLM, config, fewer, "1 slots get no w1"
            )
        # Not fused, the shared expert is a linear layer, which pads a scale that is short.
        with _server(rank=1, size=2):
            config = ModelConfig(str(self.path), dtype="bfloat16")
            short_scale = {**weights, scale: weights[scale][:1]}
            self.assert_refused(
                DeepseekV4ForCausalLM,
                config,
                short_scale,
                r"weight_scale_inv: \(1, 4\) is not \(2, 4\)",
            )
        # A paged expert without a slot looks like one of another rank.
        paged = SimpleNamespace(moe=SimpleNamespace(enable_paged_experts=True))
        with _server(), patch.object(experts, "get_exec", return_value=paged):
            config = ModelConfig(str(self.path), dtype="bfloat16")
            self.assert_refused(DeepseekV4ForCausalLM, config, weights, "paged experts")

    def test_only_the_fp8_checkpoint_has_a_layout(self):
        """An export that is not quantized, or one in another format, loads as before."""
        for quantization, applies in (
            (CONFIG["quantization_config"], True),
            ({"quant_method": "quark"}, False),
            (None, False),
        ):
            config = {**CONFIG, "quantization_config": quantization}
            if quantization is None:
                del config["quantization_config"]
            # A config is read once for each directory.
            path = Path(self.enterContext(tempfile.TemporaryDirectory()))
            (path / "config.json").write_text(json.dumps(config))
            hf_config = ModelConfig(str(path), dtype="bfloat16").hf_config
            for model in (DeepseekV4ForCausalLM, DeepseekV4ForCausalLMDSpark):
                with self.subTest(model=model.__name__, quantization=quantization):
                    self.assertEqual(model.weight_layout.applies_to(hf_config), applies)


if __name__ == "__main__":
    unittest.main()
