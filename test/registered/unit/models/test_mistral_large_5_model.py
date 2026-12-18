"""Mistral 5 (NemoChonk) checkpoint support on CPU: params.json parsing into the
Nemotron Shortcut layout, the checkpoint-to-SGLang tensor mapping, and the GDP
projection fusion."""

import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.mistral_large_5 import (  # noqa: E402
    MistralLarge5Config,
    parse_hybrid_layer_pattern,
)
from sglang.srt.hf_transformers.mistral_utils import load_mistral_config  # noqa: E402
from sglang.srt.layers.quantization.mistral5_mx import Mistral5MxConfig  # noqa: E402
from sglang.srt.models.mistral_large_5 import (  # noqa: E402
    MistralLarge5WeightMapper,
    gdp_fused_weights,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


# A trimmed NemoChonk-Nano params.json: the field names and structure are the
# checkpoint's; dimensions are shrunk.
PATTERN = "M-ME*E-"
PARAMS = {
    "dim": 64,
    "n_heads": 2,
    "n_kv_heads": 1,
    "head_dim": 16,
    "hidden_dim": 32,
    "norm_eps": 1e-5,
    "vocab_size": 128,
    "max_position_embeddings": 4096,
    "squared_relu_tanh_clamp_scale": 16.0,
    "hybrid_layer_pattern": PATTERN,
    "gdp": {
        "conv_kernel_size": 4,
        "decay": {"activation": "softplus", "lower_bound": None},
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "num_householder": 3,
        "output_gate": "mamba2",
        "qk_head_dim": 8,
        "v_head_dim": 4,
    },
    "dsa": {
        "fp8_indexer": True,
        "fp8_kv_cache": True,
        "head_dim": 128,
        "n_heads": 2,
        "norm_eps": 1e-6,
        "sharing": "off,off,off,off,full,off,off",
        "topk": 4,
    },
    "moe": {
        "expert_hidden_dim": 8,
        "expert_latent_dim": 16,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "num_shared_experts": 1,
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "routed_scale": 3.16,
        "router_bias_space": "score",
    },
    "mtp": {"depth": 3, "n_layers": 1, "shortcut_moe": True},
    "residual": {
        "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
    },
    "tied_embeddings": False,
    "unemb_logits_in_fp32": True,
}

# Tensor names of the checkpoint, by block kind (experts trimmed to two).
_CONNECTIONS = [
    f"{kind}_connection.{tail}"
    for kind in ("attention", "ffn")
    for tail in (
        "reader.read_logit",
        "writer.discount.retention_logit",
        "writer.write_logit",
    )
]
_GDP = [
    "attention.decay.A_log",
    "attention.decay.dt_bias",
    "attention.o_norm.weight",
    "attention.wo.weight",
    *(f"attention.{p}.weight" for p in ("wo_gate", "wv", "wk", "wq", "w_beta")),
    "attention.w_decay.weight",
    *(f"attention.{p}_conv1d.weight" for p in ("v", "k", "q")),
    "attention_norm.weight",
]
_MOE = [
    "ffn_norm.weight",
    "gate.weight",
    "router_biases",
    "routed_expert_up_proj.weight",
    "routed_expert_norm.weight",
    "routed_expert_down_proj.weight",
    "shortcut_moe_pre_norm.weight",
    *(
        f"shared_experts.{w}.{t}"
        for w in ("w1", "w2")
        for t in ("weight", "qscale_weight")
    ),
    *(
        f"experts.{e}.{w}.{t}"
        for e in (0, 1)
        for w in ("w1", "w2")
        for t in ("weight", "weight_scale")
    ),
]
_ATTENTION = [
    "attention_norm.weight",
    *(
        f"attention.{p}.{t}"
        for p in ("wq", "wk", "wv", "wo")
        for t in ("weight", "qscale_weight")
    ),
    "attention.indexer.k_norm.bias",
    "attention.indexer.k_norm.weight",
    "attention.indexer.q_input_norm.bias",
    "attention.indexer.q_input_norm.weight",
    "attention.indexer.weights_proj.weight",
    "attention.indexer.wk.weight",
    "attention.indexer.wq_b.weight",
    "attention.indexer.wq_b.qscale_weight",
]
_MLP = [
    "ffn_norm.weight",
    *(f"ffn.ffn.{w}.{t}" for w in ("w1", "w2") for t in ("weight", "qscale_weight")),
]
CHECKPOINT = [
    "tok_embeddings.weight",
    "norm.weight",
    "output.weight",
    "wide_residual_readout.read_logit",
    *(f"layers.0.{n}" for n in _GDP + _CONNECTIONS[:3]),
    *(f"layers.1.{n}" for n in _MLP + _CONNECTIONS[3:]),
    *(
        f"layers.2.{n}"
        for n in _GDP + _MOE + _CONNECTIONS + ["shortcut_moe_reader.read_logit"]
    ),
    *(
        f"layers.4.{n}"
        for n in _ATTENTION + _MOE + _CONNECTIONS + ["shortcut_moe_reader.read_logit"]
    ),
    *(f"layers.6.{n}" for n in _MLP + _CONNECTIONS[3:]),
    "mtp_norm_e.weight",
    "mtp_norm_h.weight",
    "mtp_norm.weight",
    "mtp_linear.weight",
    "mtp_linear.qscale_weight",
    *(f"mtp_layers.0.{n}" for n in _ATTENTION + _MOE),
]

# GDP sizes of PARAMS: H heads, n Householder slots, key and value head dims.
H, N, DK, DV = 2, 3, 8, 4


# Rows of each fused GDP tensor; the checkpoint stores them head-major [H, n, d].
_GDP_ROWS = {
    "wo_gate": H * DV,
    "wv": H * N * DV,
    "wk": H * N * DK,
    "wq": H * DK,
    "w_beta": H * N,
    "w_decay": H,
    "v_conv1d": H * N * DV,
    "k_conv1d": H * N * DK,
    "q_conv1d": H * DK,
}


def _tensor(name: str) -> torch.Tensor:
    """A placeholder; GDP projections get their real row counts for the fusion."""
    layer, _, tail = name.removeprefix("layers.").partition(".")
    part = tail.removeprefix("attention.").removesuffix(".weight")
    if layer in ("0", "2") and tail.startswith("attention.") and part in _GDP_ROWS:
        return torch.zeros(_GDP_ROWS[part], 4 if part.endswith("conv1d") else 1)
    return torch.zeros(1)


def _load(params=PARAMS, checkpoint=CHECKPOINT) -> MistralLarge5Config:
    with tempfile.TemporaryDirectory() as path:
        with open(os.path.join(path, "params.json"), "w") as f:
            json.dump(params, f)
        with open(os.path.join(path, "consolidated.safetensors.index.json"), "w") as f:
            json.dump(
                {"weight_map": {n: "consolidated.safetensors" for n in checkpoint}}, f
            )
        return load_mistral_config(path)


def _map_all(config: MistralLarge5Config, *, mtp: bool, checkpoint=CHECKPOINT):
    quant = Mistral5MxConfig.from_config(config.quantization_config)
    mapper = MistralLarge5WeightMapper(config.text_config, quant, mtp=mtp)
    out = []
    # quantize_mxfp8 runs on the GPU; the pairing, not the cast, is under test.
    with patch(
        "sglang.srt.models.mistral_large_5.quantize_mxfp8",
        side_effect=lambda w, s: (w, s),
    ):
        for name in checkpoint:
            out += [n for n, _ in mapper.map(name, _tensor(name))]
    return out, mapper


class TestHybridLayerPattern(CustomTestCase):
    def test_moe_belongs_to_the_mixer_before_it(self):
        # E holds no checkpoint layer of its own: its MoE tensors live under
        # the preceding mixer's id, so the ids skip every E position.
        types, ids = parse_hybrid_layer_pattern(PATTERN)
        self.assertEqual(
            types,
            ["linear_attention", "mlp", "shortcut_moe_gdp", "shortcut_moe_attn", "mlp"],
        )
        self.assertEqual(ids, [0, 1, 2, 4, 6])

    def test_malformed_patterns_are_rejected(self):
        for pattern in ("E-", "-E", "MEE", "MX"):
            with self.assertRaises(ValueError, msg=pattern):
                parse_hybrid_layer_pattern(pattern)
        # Attention without a shortcut MoE has no SGLang layer type.
        with self.assertRaises(NotImplementedError):
            parse_hybrid_layer_pattern("M*-")


class TestParams(CustomTestCase):
    def _text(self, **overrides):
        params = copy.deepcopy(PARAMS)
        for key, value in overrides.items():
            section, _, field = key.partition("__")
            if field:
                params[section][field] = value
            else:
                params[section] = value
        return _load(params).text_config

    def test_checkpoint_fields_map_to_the_shortcut_layout(self):
        text = self._text()
        self.assertEqual(text.model_type, "mistral_large_5_text")
        self.assertEqual(text.checkpoint_layer_ids, [0, 1, 2, 4, 6])
        # Nano: no decay clamp, routing bias added to the sigmoid score.
        self.assertIsNone(text.gdp_g_clamp_value)
        self.assertEqual(text.moe_router_bias_space, "score")
        self.assertEqual(text.moe_shared_expert_intermediate_size, 8)
        self.assertEqual(text.num_nextn_predict_layers, 3)
        self.assertTrue(text.mtp_shortcut_moe)
        self.assertTrue(text.lm_head_in_fp32)
        self.assertFalse(text.residual_in_fp32)
        self.assertTrue(text.dsa_fp8_kv_cache)
        self.assertFalse(self._text(dsa__fp8_kv_cache=False).dsa_fp8_kv_cache)

    def test_flash_variant_fields(self):
        text = self._text(
            gdp=dict(PARAMS["gdp"], decay={"lower_bound": -20.0}),
            moe__router_bias_space="logit",
            mtp={"depth": 3, "n_layers": 1},
        )
        # lower_bound bounds log-decay from below: g is clamped at +20.
        self.assertEqual(text.gdp_g_clamp_value, 20.0)
        self.assertEqual(text.moe_router_bias_space, "logit")
        self.assertFalse(text.mtp_shortcut_moe)
        self.assertEqual(self._text(mtp={}).num_nextn_predict_layers, 0)

    def test_unsupported_variants_are_rejected(self):
        for overrides in (
            dict(dsa__sharing="off,off,off,off,shared,off,off"),
            dict(dsa__fp8_indexer=False),
            dict(moe__renorm_strategy="SOFTMAX"),
            dict(gdp__n_v_heads=4),
        ):
            with self.assertRaises(NotImplementedError, msg=str(overrides)):
                self._text(**overrides)


class TestGdpFusion(CustomTestCase):
    def test_slots_become_householder_major(self):
        # Each checkpoint row holds its (head, slot, dim) id; SGLang wants
        # [z, V_0..V_n-1, K_0..K_n-1, Q, b_0..b_n-1, a] with heads inside slots.
        def ids(heads, slots, dim):
            h, s, d = torch.meshgrid(
                torch.arange(heads),
                torch.arange(slots),
                torch.arange(dim),
                indexing="ij",
            )
            return (h * 10000 + s * 100 + d).reshape(-1, 1).float()

        def slot_major(heads, slots, dim):
            return (
                ids(heads, slots, dim)
                .view(heads, slots, dim)
                .transpose(0, 1)
                .reshape(-1, 1)
            )

        parts = {
            "wo_gate": ids(H, 1, DV) + 0.5,
            "wv": ids(H, N, DV),
            "wk": ids(H, N, DK),
            "wq": ids(H, 1, DK) + 0.25,
            "w_beta": ids(H, N, 1),
            "w_decay": ids(H, 1, 1) + 0.75,
            "v_conv1d": ids(H, N, DV),
            "k_conv1d": ids(H, N, DK),
            "q_conv1d": ids(H, 1, DK) + 0.25,
        }
        text = _load().text_config
        in_proj, conv = gdp_fused_weights(parts, text)
        expected = torch.cat(
            [
                parts["wo_gate"],
                slot_major(H, N, DV),
                slot_major(H, N, DK),
                parts["wq"],
                slot_major(H, N, 1),
                parts["w_decay"],
            ]
        )
        torch.testing.assert_close(in_proj, expected)
        torch.testing.assert_close(
            conv.squeeze(1),
            torch.cat([slot_major(H, N, DV), slot_major(H, N, DK), parts["q_conv1d"]]),
        )


class TestWeightMapper(CustomTestCase):
    def test_every_tensor_loads_once_into_target_or_draft(self):
        config = _load()
        target, target_mapper = _map_all(config, mtp=False)
        draft, draft_mapper = _map_all(config, mtp=True)
        target_mapper.finish()
        draft_mapper.finish()
        for names in (target, draft):
            self.assertEqual(len(names), len(set(names)))
        self.assertFalse(any(n.startswith("mtp.") for n in target))
        self.assertTrue(all(n.startswith("mtp.") for n in draft))
        # Each GDP mixer fuses its 9 tensors into in_proj and conv1d.
        for layer in (0, 2):
            prefix = f"model.language_model.layers.{layer}.mixer."
            self.assertIn(prefix + "in_proj.weight", target)
            self.assertIn(prefix + "conv1d.weight", target)
        # Every checkpoint qscale_weight pairs with its weight into an MXFP8
        # weight_scale: the quantization config and the loader name modules alike.
        scaled = {
            n.removesuffix("_scale")
            for n in target + draft
            if n.endswith(".weight_scale") and ".experts." not in n
        }
        qscales = sum(n.endswith(".qscale_weight") for n in CHECKPOINT)
        # The draft serves dense attention: its indexer wq_b is not loaded.
        self.assertEqual(len(scaled), qscales - 1)
        self.assertNotIn("mtp.block.self_attn.indexer.wq_b.weight", draft)

    def test_missing_or_unknown_tensors_fail_loudly(self):
        config = _load()
        missing = [n for n in CHECKPOINT if n != "layers.2.attention.wk.weight"]
        _, mapper = _map_all(config, mtp=False, checkpoint=missing)
        with self.assertRaises(ValueError):
            mapper.finish()
        with self.assertRaises(KeyError):
            _map_all(config, mtp=False, checkpoint=["layers.4.attention.wz.weight"])


if __name__ == "__main__":
    unittest.main()
