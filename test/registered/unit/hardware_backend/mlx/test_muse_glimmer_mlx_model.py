"""Unit tests for the Muse Glimmer MLX model file's load path — no weights, no server.

Small synthetic checkpoints cover the original exports and packed INT4:

1. ``flatten_rc_config`` — RC nested-config translation, including the two
   convention conversions (qk_scale_factor gains sqrt(head_dim); NoPE layers
   come from zeros in ``layer_rope_theta``).
2. ``ModelArgs`` validation — derived ``no_rope_layers``/``layer_types``,
   rejection of inconsistent or malformed lists, format-version check.
3. ``sanitize`` — all three accepted weight layouts (raw HF, RC multimodal,
   packaged) plus rejection of incomplete or mislabeled checkpoints. The
   positional RC norm renames and the per-head q/gate interleave are verified
   numerically, since getting either silently wrong still yields a model that
   runs but computes garbage.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=6, suite="extra-unit-test-mlx")

_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
_SKIP_REASON = "requires mlx + mlx_lm"

if _HAS_MLX:
    import mlx.core as mx
    import mlx.nn as nn

    from sglang.srt.hardware_backend.mlx.kv_cache import (
        BatchedDecodeContext,
        ContiguousAttentionKVCache,
        WindowedAttentionKVCache,
        clear_context,
        set_context,
    )
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.hardware_backend.mlx.models.muse_glimmer_mlx import (
        Model,
        ModelArgs,
        flatten_rc_config,
    )

# Tiny architecture: 4 layers so the derived NoPE pattern (last layer NoPE
# with every_n_layers_nope=4) exercises both layer types.
_TINY = dict(
    hidden_size=8,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    intermediate_size=16,
    vocab_size=32,
    every_n_layers_nope=4,
    sliding_window=4,
    max_position_embeddings=64,
)

_RC_TEXT_CONFIG = dict(
    hidden_size=8,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    intermediate_size=16,
    vocab_size=32,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
    max_position_embeddings=64,
    qk_scale_factor=0.5,
    output_multiplier=0.2,
    final_logit_softcapping=20.0,
    sliding_window=4,
    layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
)


def _raw_weights(args):
    """A complete raw HF export with deterministic values."""
    mx.random.seed(0)
    H, D, hid = args.num_attention_heads, args.head_dim, args.hidden_size
    kv = args.num_key_value_heads * D
    weights = {
        "model.embed_tokens.weight": mx.random.normal((args.vocab_size, hid)),
        "model.norm.weight": mx.random.normal((hid,)),
        "lm_head.weight": mx.random.normal((args.vocab_size, hid)),
    }
    for i in range(args.num_hidden_layers):
        p = f"model.layers.{i}."
        weights.update(
            {
                p + "self_attn.q_proj.weight": mx.random.normal((H * D, hid)),
                p + "self_attn.k_proj.weight": mx.random.normal((kv, hid)),
                p + "self_attn.v_proj.weight": mx.random.normal((kv, hid)),
                p + "self_attn.o_proj.weight": mx.random.normal((hid, H * D)),
                p + "self_attn.output_gate_proj.weight": mx.random.normal((H * D, hid)),
                p + "input_layernorm.weight": mx.full((hid,), 0.10),
                p + "post_attn_norm.weight": mx.full((hid,), 0.20),
                p + "post_attention_layernorm.weight": mx.full((hid,), 0.30),
                p + "post_ffn_norm.weight": mx.full((hid,), 0.40),
                p + "mlp.gate_proj.weight": mx.random.normal(
                    (args.intermediate_size, hid)
                ),
                p + "mlp.up_proj.weight": mx.random.normal(
                    (args.intermediate_size, hid)
                ),
                p + "mlp.down_proj.weight": mx.random.normal(
                    (hid, args.intermediate_size)
                ),
            }
        )
    return weights


def _rc_weights(args):
    """The same export in the RC multimodal layout (nested prefix, RC names,
    a vision tower to be dropped, no output-gate fusion)."""
    raw = _raw_weights(args)
    rc = {}
    renames = {
        "self_attn.output_gate_proj.weight": "self_attn.gate_proj.weight",
        "post_attn_norm.weight": "post_attention_layernorm.weight",
        "post_attention_layernorm.weight": "pre_feedforward_layernorm.weight",
        "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
    }
    for name, w in raw.items():
        if not name.startswith("model."):
            rc[name] = w  # lm_head stays top-level in the RC layout too
            continue
        rest = name[len("model.") :]
        for raw_suffix, rc_suffix in renames.items():
            if rest.endswith(raw_suffix):
                rest = rest[: -len(raw_suffix)] + rc_suffix
                break
        rc["model.language_model." + rest] = w
    rc["model.vision_tower.patch_embed.weight"] = mx.zeros((4, 4))
    return rc


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestFlattenRcConfig(CustomTestCase):
    def test_field_mapping_and_conversions(self):
        flat = flatten_rc_config({"text_config": dict(_RC_TEXT_CONFIG)})
        self.assertEqual(flat["model_type"], "muse_glimmer")
        # RC qk_scale_factor is against SDPA's 1/sqrt(head_dim).
        self.assertAlmostEqual(flat["qk_scale_factor"], 0.5 * 4**0.5)
        self.assertEqual(flat["output_soft_cap_temp"], 20.0)
        # The current vendor export stores q/k in the NeoX rotary
        # layout; the RC path always reads that convention.
        self.assertIs(flat["rope_is_neox_style"], True)
        # normalize_tok_embeddings must stay at the ModelArgs default (True):
        # the 20260806 export ships the raw table (needs the runtime norm),
        # and on older baked-table exports the scaleless RMS norm is
        # idempotent, so always-on covers both generations.
        self.assertNotIn("normalize_tok_embeddings", flat)
        self.assertIs(ModelArgs.normalize_tok_embeddings, True)
        # Zeros in layer_rope_theta mark NoPE layers.
        self.assertEqual(flat["no_rope_layers"], [1, 1, 1, 0])

    def test_non_silu_activation_rejected(self):
        cfg = dict(_RC_TEXT_CONFIG, hidden_activation="gelu")
        with self.assertRaisesRegex(ValueError, "silu"):
            flatten_rc_config({"text_config": cfg})

    def test_model_args_from_dict_accepts_rc_schema(self):
        args = ModelArgs.from_dict({"text_config": dict(_RC_TEXT_CONFIG)})
        self.assertEqual(args.no_rope_layers, [1, 1, 1, 0])
        self.assertEqual(
            args.layer_types,
            ["sliding_attention"] * 3 + ["full_attention"],
        )


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestModelArgsValidation(CustomTestCase):
    def test_derives_nope_and_layer_types(self):
        args = ModelArgs(**_TINY)
        self.assertEqual(args.no_rope_layers, [1, 1, 1, 0])
        self.assertEqual(
            args.layer_types,
            ["sliding_attention"] * 3 + ["full_attention"],
        )

    def test_layer_types_must_match_no_rope_layers(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            ModelArgs(**_TINY, layer_types=["full_attention"] * 4)

    def test_wrong_length_no_rope_layers_rejected(self):
        with self.assertRaisesRegex(ValueError, "entries"):
            ModelArgs(**_TINY, no_rope_layers=[1, 0])

    def test_non_binary_no_rope_flags_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-binary"):
            ModelArgs(**_TINY, no_rope_layers=[1, 1, 2, 0])

    def test_unknown_format_version_rejected(self):
        with self.assertRaisesRegex(ValueError, "muse_glimmer_mlx_format"):
            ModelArgs(**_TINY, muse_glimmer_mlx_format=99)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestSanitize(CustomTestCase):
    def _model(self, **overrides):
        return Model(ModelArgs(**dict(_TINY, **overrides)))

    def test_raw_export_folds_norms_and_fuses_gate(self):
        model = self._model()
        raw = _raw_weights(model.args)
        out = model.sanitize(dict(raw))

        # Offset norms gain +1.0; the final norm does not.
        norm = out["model.layers.0.input_layernorm.weight"]
        self.assertTrue(mx.allclose(norm, mx.full(norm.shape, 1.10)))
        self.assertTrue(mx.allclose(out["model.norm.weight"], raw["model.norm.weight"]))

        # q/gate interleave is per-head [q_head; gate_head].
        H, D = model.args.num_attention_heads, model.args.head_dim
        hid = model.args.hidden_size
        fused = out["model.layers.0.self_attn.q_proj.weight"]
        self.assertEqual(tuple(fused.shape), (2 * H * D, hid))
        per_head = fused.reshape(H, 2 * D, hid)
        q = raw["model.layers.0.self_attn.q_proj.weight"].reshape(H, D, hid)
        g = raw["model.layers.0.self_attn.output_gate_proj.weight"].reshape(H, D, hid)
        self.assertTrue(mx.allclose(per_head[:, :D, :], q))
        self.assertTrue(mx.allclose(per_head[:, D:, :], g))
        self.assertNotIn("model.layers.0.self_attn.output_gate_proj.weight", out)

    def test_sanitized_raw_weights_load_and_forward(self):
        model = self._model()
        out = model.sanitize(_raw_weights(model.args))
        model.load_weights(list(out.items()))
        logits = model(mx.array([[1, 2, 3]], dtype=mx.int32), cache=model.make_cache())
        self.assertEqual(tuple(logits.shape), (1, 3, model.args.vocab_size))
        self.assertTrue(bool(mx.all(mx.isfinite(logits))))

    def test_rc_layout_positional_renames(self):
        model = self._model()
        out = model.sanitize(_rc_weights(model.args))
        # Distinct per-norm constants prove each RC name landed in its
        # positional slot (+1 folded): RC post_attention_layernorm ->
        # raw post_attn_norm (0.20), RC pre_feedforward_layernorm ->
        # raw post_attention_layernorm (0.30).
        for raw_name, value in (
            ("input_layernorm", 1.10),
            ("post_attn_norm", 1.20),
            ("post_attention_layernorm", 1.30),
            ("post_ffn_norm", 1.40),
        ):
            w = out[f"model.layers.0.{raw_name}.weight"]
            self.assertTrue(
                mx.allclose(w, mx.full(w.shape, value)),
                f"{raw_name} expected {value}",
            )
        self.assertFalse(any("vision" in k for k in out))
        self.assertFalse(any("language_model" in k for k in out))

    def test_packaged_artifact_passes_through(self):
        model = self._model(muse_glimmer_mlx_format=1)
        packaged = {"model.embed_tokens.weight": mx.zeros((32, 8))}
        self.assertIs(model.sanitize(packaged), packaged)

    def test_packaged_marker_with_raw_keys_rejected(self):
        model = self._model(muse_glimmer_mlx_format=1)
        raw = _raw_weights(ModelArgs(**_TINY))
        with self.assertRaisesRegex(ValueError, "raw-checkpoint keys"):
            model.sanitize(raw)

    def test_incomplete_raw_checkpoint_rejected(self):
        model = self._model()
        raw = _raw_weights(model.args)
        del raw["model.layers.0.mlp.up_proj.weight"]
        with self.assertRaisesRegex(ValueError, "missing"):
            model.sanitize(raw)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestFractionalQ4(CustomTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.config = dict(
            model_type="muse_glimmer",
            quantization_config=dict(
                quant_method="fractional_q4", format="packed", bits=4, group_size=256
            ),
            text_config=dict(
                _RC_TEXT_CONFIG,
                hidden_size=256,
                head_dim=128,
                intermediate_size=512,
                vocab_size=256,
                num_hidden_layers=2,
                max_position_embeddings=4096,
                sliding_window=2048,
                layer_rope_theta=[500000.0, 0],
            ),
        )
        self.weights = {}
        self.prefix = "model.language_model.layers.0."
        for key, w in _rc_weights(ModelArgs.from_dict(self.config)).items():
            if "vision_tower" in key:
                continue
            if w.ndim == 1:
                self.weights[key] = w.astype(mx.bfloat16)
                continue
            rows, cols = w.shape
            gate = key.endswith("self_attn.gate_proj.weight")
            zero, diag, scale = (9, 7, 1.0) if gate else (4, 6, 0.5)
            q = mx.where(mx.eye(rows, cols), diag, zero).astype(mx.uint8)
            self.weights[key + "_packed"] = q[:, ::2] | (q[:, 1::2] << 4)
            shape = (rows, cols // 256)
            self.weights[key + "_scale"] = mx.full(shape, scale, mx.float16)
            self.weights[key + "_offset"] = mx.full(shape, -zero, mx.float16)

    def load(self):
        (self.path / "config.json").write_text(json.dumps(self.config))
        shard = "model-00001-of-00002.safetensors"
        index = dict.fromkeys(self.weights, shard)
        index["model.vision_tower.layers.0.mlp.fc1.weight_packed"] = (
            "model-00002-of-00002.safetensors"
        )
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        mx.save_safetensors(str(self.path / shard), self.weights)
        return MlxModelRunner(
            model_path=str(self.path), disable_radix_cache=True, pool_size=4096
        )

    def test_embedding_and_distinct_adjacent_groups(self):
        embed = "model.language_model.embed_tokens.weight"
        self.weights[embed + "_packed"][5, :8] = mx.array(
            [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], mx.uint8
        )
        self.weights[embed + "_offset"][5] = -7.25
        down = self.prefix + "mlp.down_proj.weight"
        self.weights[down + "_packed"][0] = 0x54
        self.weights[down + "_scale"][0] = mx.array([0.25, 0.5])
        self.weights[down + "_offset"][0] = mx.array([-3.75, -4.5])
        model = self.load().model
        values = model.model.embed_tokens(mx.array([[5]]))
        self.assertEqual(values.dtype, mx.float16)
        self.assertEqual(
            values[0, 0, :16].tolist(), [(i - 7.25) * 0.5 for i in range(16)]
        )
        proj = model.layers[0].mlp.down_proj
        self.assertIsInstance(proj, nn.QuantizedLinear)
        self.assertEqual(proj.group_size, 128)
        indices = mx.array([0, 1, 128, 255, 256, 257, 384, 511])
        x = (indices[:, None] == mx.arange(512)).astype(mx.float16)
        self.assertEqual(
            proj(x)[:, 0].tolist(),
            [0.0625, 0.3125, 0.0625, 0.3125, -0.25, 0.25, -0.25, 0.25],
        )

    def test_fused_gate_norms_and_head(self):
        runner = self.load()
        self.assertEqual(runner._get_attn_config(), (1, 128, mx.float16))
        model = runner.model
        ids = mx.array([[11, 132]])
        emb = model.model.embed_tokens(ids)
        layer = model.layers[0]
        q = layer.self_attn._inner.q_proj(emb).reshape(1, 2, 2, 256)
        heads = emb.reshape(1, 2, 2, 128)
        self.assertTrue(mx.array_equal(q[..., :128], heads))
        self.assertTrue(mx.array_equal(q[..., 128:], -2 * heads))
        for norm, offset in [
            (layer.input_layernorm, 0.1),
            (layer.post_attn_norm, 0.2),
            (layer.post_attention_layernorm, 0.3),
            (layer.post_ffn_norm, 0.4),
        ]:
            self.assertTrue(
                mx.all(
                    norm.weight == mx.array(offset, mx.bfloat16).astype(mx.float16) + 1
                )
            )
        self.assertTrue(
            mx.array_equal(
                model.model.norm.weight,
                self.weights["model.language_model.norm.weight"].astype(mx.float16),
            )
        )
        hidden = model.model(ids).astype(mx.float32)
        self.assertTrue(
            mx.allclose(model(ids), 20 * mx.tanh(hidden * 0.2 / 20), atol=0.002)
        )

    def test_decode_sees_exact_window(self):
        model = self.load().model
        x = mx.zeros((1, 2048, 256), mx.float16)
        x[:, 0, :] = 4096
        x[:, 1, :] = 2048
        for i, cache, expected in [
            (0, WindowedAttentionKVCache(2048), 0.5),
            (1, ContiguousAttentionKVCache(), 1.5),
        ]:
            attn = model.layers[i].self_attn
            mx.eval(attn(x, mask="causal", cache=cache))
            ctx = BatchedDecodeContext(
                batch_size=1,
                seq_lens=[2048],
                attention_layer_caches=[[cache]],
                attention_pool_index_by_layer={i: 0},
            )
            set_context(ctx)
            try:
                output = attn(x[:, -1:])
            finally:
                clear_context()
            self.assertTrue(
                mx.allclose(output, mx.full_like(output, expected), atol=0.002)
            )

    def test_reject_unexpected_text_tensor(self):
        self.weights[self.prefix + "mlp.extra.weight"] = mx.zeros((1,))
        with self.assertRaises(ValueError):
            self.load()

    def test_reject_foreign_group_size(self):
        self.config["quantization_config"]["group_size"] = 128
        with self.assertRaises(ValueError):
            self.load()

    def test_reject_incomplete_or_malformed_offset(self):
        key = self.prefix + "self_attn.gate_proj.weight_offset"
        self.weights[key] = mx.zeros((256, 2), mx.float16)
        with self.assertRaises(ValueError):
            self.load()
        del self.weights[key]
        with self.assertRaises(ValueError):
            self.load()


if __name__ == "__main__":
    unittest.main()
