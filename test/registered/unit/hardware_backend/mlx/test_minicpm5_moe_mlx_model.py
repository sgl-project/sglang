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
"""Unit tests for the vendored MiniCPM5 MoE MLX model — no real weights.

Covers the four things that made ``openbmb/MiniCPM5-15B-A2.5B-MLX`` fail on
the MLX backend before this port:

1. architecture resolution — ``mlx_lm._get_classes`` must find
   ``mlx_lm.models.minicpm5_moe`` once the vendored module is registered;
2. the checkpoint schema — ``sanitize`` accepts the HF-canonical key set
   (dense layer 0, MoE layers 1..N, router bias, shared + stacked experts)
   and rejects incomplete exports;
3. the math — outputs match an independent PyTorch reference implementing
   gated attention, DeepSeek-V3-style sigmoid routing and the shared expert;
4. the runtime — ``mlx_lm.load_model`` builds a working model from a tiny
   synthetic checkpoint, including the 4-bit affine layout the real repo
   ships, and incremental decoding matches a full prefill.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=25, suite="extra-unit-test-mlx")

_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
_SKIP_REASON = "requires mlx + mlx_lm"

try:
    import torch
except ImportError:  # pragma: no cover - CI MLX lanes ship torch
    torch = None

if _HAS_MLX:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _get_classes, load_config, load_model

    from sglang.srt.hardware_backend.mlx.models import (
        VENDORED_MODEL_ARCHITECTURES,
        install_vendored_model_architectures,
    )
    from sglang.srt.hardware_backend.mlx.models.minicpm5_moe_mlx import (
        Model,
        ModelArgs,
    )

# Tiny architecture: 3 layers so layer 0 is dense and 1-2 are MoE, 2 KV heads
# so GQA broadcast is exercised, 8 experts with 3 selected.
_TINY = dict(
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    intermediate_size=64,
    moe_intermediate_size=32,
    vocab_size=48,
    n_routed_experts=8,
    num_experts_per_tok=3,
    first_k_dense_replace=1,
    rms_norm_eps=1e-6,
    rope_theta=5_000_000.0,
)

_TOKENS = [1, 5, 7, 2, 9]


def _tiny_args(**overrides) -> "ModelArgs":
    return ModelArgs(**{**_TINY, **overrides})


def _tiny_weights(args: "ModelArgs", seed: int = 0) -> dict:
    """A complete MiniCPM5 MoE checkpoint with deterministic values."""
    rng = np.random.default_rng(seed)

    def norm(shape, scale=1.0):
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    H, Hk, D = args.num_attention_heads, args.num_key_value_heads, args.head_dim
    hid, V = args.hidden_size, args.vocab_size

    weights = {
        "model.embed_tokens.weight": norm((V, hid), 0.5),
        "model.norm.weight": (1.0 + 0.1 * rng.standard_normal(hid)).astype(
            np.float32
        ),
        "lm_head.weight": norm((V, hid), 0.5),
    }
    for i in range(args.num_hidden_layers):
        p = f"model.layers.{i}."
        weights.update(
            {
                p + "self_attn.q_proj.weight": norm((2 * H * D, hid), 0.2),
                p + "self_attn.k_proj.weight": norm((Hk * D, hid), 0.2),
                p + "self_attn.v_proj.weight": norm((Hk * D, hid), 0.2),
                p + "self_attn.o_proj.weight": norm((hid, H * D), 0.2),
                p + "input_layernorm.weight": (
                    1.0 + 0.1 * rng.standard_normal(hid)
                ).astype(np.float32),
                p + "post_attention_layernorm.weight": (
                    1.0 + 0.1 * rng.standard_normal(hid)
                ).astype(np.float32),
            }
        )
        if i < args.first_k_dense_replace:
            weights.update(
                {
                    p + "mlp.gate_proj.weight": norm(
                        (args.intermediate_size, hid), 0.2
                    ),
                    p + "mlp.up_proj.weight": norm(
                        (args.intermediate_size, hid), 0.2
                    ),
                    p + "mlp.down_proj.weight": norm(
                        (hid, args.intermediate_size), 0.2
                    ),
                }
            )
        else:
            E, M = args.n_routed_experts, args.moe_intermediate_size
            weights.update(
                {
                    p + "mlp.gate.weight": norm((E, hid), 0.5),
                    p + "mlp.gate.e_score_correction_bias": (
                        0.1 * rng.standard_normal(E)
                    ).astype(np.float32),
                    p + "mlp.switch_mlp.gate_proj.weight": norm((E, M, hid), 0.2),
                    p + "mlp.switch_mlp.up_proj.weight": norm((E, M, hid), 0.2),
                    p + "mlp.switch_mlp.down_proj.weight": norm((E, hid, M), 0.2),
                    p + "mlp.shared_experts.gate_proj.weight": norm((M, hid), 0.2),
                    p + "mlp.shared_experts.up_proj.weight": norm((M, hid), 0.2),
                    p + "mlp.shared_experts.down_proj.weight": norm((hid, M), 0.2),
                }
            )
    return weights


def _load_mlx_model(args: "ModelArgs", weights: dict) -> "Model":
    model = Model(args)
    model.load_weights(
        list(model.sanitize({k: mx.array(v) for k, v in weights.items()}).items())
    )
    mx.eval(model.parameters())
    return model


def _torch_reference(args: "ModelArgs", weights: dict, tokens) -> np.ndarray:
    """Independent PyTorch implementation of the MiniCPM5 MoE decoder."""
    H = args.num_attention_heads
    Hk = args.num_key_value_heads
    D = args.head_dim
    eps = args.rms_norm_eps

    def T(name):
        return torch.from_numpy(weights[name]).float()

    def rms(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight

    def swiglu(x, prefix):
        return (
            torch.nn.functional.silu(x @ T(prefix + "gate_proj.weight").T)
            * (x @ T(prefix + "up_proj.weight").T)
        ) @ T(prefix + "down_proj.weight").T

    def rope(x, positions):
        inv = 1.0 / (args.rope_theta ** (torch.arange(0, D, 2).float() / D))
        freqs = positions[:, :, None].float() * inv[None, None, :]
        emb = torch.cat([freqs, freqs], -1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]
        rotated = torch.cat([-x[..., D // 2 :], x[..., : D // 2]], -1)
        return x * cos + rotated * sin

    def moe(x, prefix):
        B, L, _ = x.shape
        flat = x.reshape(-1, args.hidden_size)
        scores = torch.sigmoid(flat @ T(prefix + "gate.weight").T)
        choice = scores + T(prefix + "gate.e_score_correction_bias")
        k = args.num_experts_per_tok
        ids = torch.topk(choice, k, dim=-1).indices
        weights_k = torch.gather(scores, 1, ids)
        weights_k = weights_k / (weights_k.sum(-1, keepdim=True) + 1e-20)

        out = torch.zeros_like(flat)
        for e in range(args.n_routed_experts):
            picked = ids == e
            rows = picked.any(-1)
            if not rows.any():
                continue
            coef = (weights_k * picked.float()).sum(-1)[rows]
            gate = flat[rows] @ T(prefix + "switch_mlp.gate_proj.weight")[e].T
            up = flat[rows] @ T(prefix + "switch_mlp.up_proj.weight")[e].T
            down = (torch.nn.functional.silu(gate) * up) @ T(
                prefix + "switch_mlp.down_proj.weight"
            )[e].T
            out[rows] += coef[:, None] * down
        routed = out * args.routed_scaling_factor
        shared = swiglu(
            x.reshape(-1, args.hidden_size), prefix + "shared_experts."
        )
        return (routed + shared).reshape(B, L, -1)

    with torch.no_grad():
        token_ids = torch.as_tensor(tokens, dtype=torch.long)
        positions = torch.arange(token_ids.shape[1])[None].expand(
            token_ids.shape[0], -1
        )
        h = T("model.embed_tokens.weight")[token_ids]
        for i in range(args.num_hidden_layers):
            p = f"model.layers.{i}."
            x = rms(h, T(p + "input_layernorm.weight"))
            B, L, _ = x.shape
            q_gate = (x @ T(p + "self_attn.q_proj.weight").T).reshape(B, L, H, 2 * D)
            q, gate = q_gate[..., :D], q_gate[..., D:]
            k = (x @ T(p + "self_attn.k_proj.weight").T).reshape(B, L, Hk, D)
            v = (x @ T(p + "self_attn.v_proj.weight").T).reshape(B, L, Hk, D)
            q = rope(q.transpose(1, 2), positions)
            k = rope(k.transpose(1, 2), positions)
            v = v.transpose(1, 2)
            repeats = H // Hk
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

            scores = (q @ k.transpose(-1, -2)) * D**-0.5
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
            scores = scores.masked_fill(causal, float("-inf")).softmax(-1)
            attn = (scores @ v).transpose(1, 2).reshape(B, L, H * D)
            attn = attn * torch.sigmoid(gate.reshape(B, L, H * D))
            h = h + attn @ T(p + "self_attn.o_proj.weight").T

            x = rms(h, T(p + "post_attention_layernorm.weight"))
            h = h + (
                swiglu(x, p + "mlp.")
                if i < args.first_k_dense_replace
                else moe(x, p + "mlp.")
            )
        h = rms(h, T("model.norm.weight"))
        return (h @ T("lm_head.weight").T).numpy()


def _write_checkpoint(directory: Path, args: "ModelArgs", weights: dict) -> None:
    config = {
        "model_type": "minicpm5_moe",
        "architectures": ["MiniCPM5MoEForCausalLM"],
        **{f.name: getattr(args, f.name) for f in args.__dataclass_fields__.values()},
    }
    (directory / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(directory / "model.safetensors"),
        {k: mx.array(v) for k, v in weights.items()},
    )


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestModelArgs(CustomTestCase):
    def test_tiny_config_round_trips(self):
        args = ModelArgs(**_TINY)
        self.assertEqual(args.n_routed_experts, 8)
        self.assertEqual(args.num_experts_per_tok, 3)
        self.assertTrue(args.use_gated_attention)

    def test_rejects_tied_embeddings(self):
        with self.assertRaisesRegex(ValueError, "tie_word_embeddings"):
            _tiny_args(tie_word_embeddings=True)

    def test_rejects_scaled_rope(self):
        with self.assertRaisesRegex(ValueError, "rope_scaling"):
            _tiny_args(rope_scaling={"type": "yarn", "factor": 2.0})

    def test_rejects_bad_topk(self):
        with self.assertRaisesRegex(ValueError, "num_experts_per_tok"):
            _tiny_args(num_experts_per_tok=9)

    def test_rejects_bad_dense_prefix(self):
        with self.assertRaisesRegex(ValueError, "first_k_dense_replace"):
            _tiny_args(first_k_dense_replace=4)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestArchitectureRegistration(CustomTestCase):
    def test_get_classes_resolves_minicpm5_moe(self):
        install_vendored_model_architectures()
        self.assertIn("minicpm5_moe", VENDORED_MODEL_ARCHITECTURES)
        model_cls, args_cls = _get_classes({"model_type": "minicpm5_moe"})
        self.assertIs(model_cls, Model)
        self.assertIs(args_cls, ModelArgs)

    def test_install_is_idempotent(self):
        install_vendored_model_architectures()
        self.assertEqual(install_vendored_model_architectures(), ())


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestSanitize(CustomTestCase):
    def test_accepts_complete_checkpoint(self):
        args = ModelArgs(**_TINY)
        weights = _tiny_weights(args)
        out = Model(args).sanitize({k: mx.array(v) for k, v in weights.items()})
        self.assertEqual(set(out), set(weights))

    def test_rejects_missing_switch_mlp(self):
        args = ModelArgs(**_TINY)
        weights = {
            k: mx.array(v)
            for k, v in _tiny_weights(args).items()
            if "switch_mlp" not in k
        }
        with self.assertRaisesRegex(ValueError, "missing keys"):
            Model(args).sanitize(weights)

    def test_rejects_unfused_q_proj_width(self):
        args = ModelArgs(**_TINY)
        weights = {k: mx.array(v) for k, v in _tiny_weights(args).items()}
        weights["model.layers.0.self_attn.q_proj.weight"] = mx.zeros(
            (args.num_attention_heads * args.head_dim, args.hidden_size)
        )
        with self.assertRaisesRegex(ValueError, "q_proj"):
            Model(args).sanitize(weights)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestForward(CustomTestCase):
    def test_cache_matches_full_prefill(self):
        args = ModelArgs(**_TINY)
        model = _load_mlx_model(args, _tiny_weights(args))

        full = model(mx.array([_TOKENS], dtype=mx.int32), cache=None)
        cache = model.make_cache()
        for token in _TOKENS[:-1]:
            model(mx.array([[token]], dtype=mx.int32), cache=cache)
        step = model(mx.array([[_TOKENS[-1]]], dtype=mx.int32), cache=cache)
        mx.eval(full, step)
        self.assertLess(float(mx.abs(full[:, -1, :] - step[:, -1, :]).max()), 1e-3)

    @unittest.skipUnless(torch is not None, "requires torch")
    def test_matches_torch_reference(self):
        args = ModelArgs(**_TINY)
        weights = _tiny_weights(args)
        model = _load_mlx_model(args, weights)

        logits = model(mx.array([_TOKENS], dtype=mx.int32), cache=model.make_cache())
        mx.eval(logits)
        reference = _torch_reference(args, weights, [_TOKENS])

        diff = np.abs(np.array(logits.astype(mx.float32)) - reference).max()
        self.assertLess(diff, 1e-4)
        np.testing.assert_array_equal(
            np.array(logits.astype(mx.float32)).argmax(-1), reference.argmax(-1)
        )


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestLoader(CustomTestCase):
    def test_mlx_lm_load_model_builds_vendored_arch(self):
        install_vendored_model_architectures()
        args = ModelArgs(**_TINY)
        weights = _tiny_weights(args)
        with tempfile.TemporaryDirectory() as tmp:
            _write_checkpoint(Path(tmp), args, weights)
            loaded, _config = load_model(Path(tmp))
        self.assertIsInstance(loaded, Model)
        logits = loaded(mx.array([_TOKENS], dtype=mx.int32), cache=None)
        mx.eval(logits)
        self.assertEqual(
            tuple(logits.shape), (1, len(_TOKENS), args.vocab_size)
        )
        self.assertTrue(bool(mx.all(mx.isfinite(logits))))

    def test_load_config_reads_vendored_model_type(self):
        args = ModelArgs(**_TINY)
        with tempfile.TemporaryDirectory() as tmp:
            _write_checkpoint(Path(tmp), args, _tiny_weights(args))
            config = load_config(Path(tmp))
        self.assertEqual(config["model_type"], "minicpm5_moe")


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestQuantizedCheckpoint(CustomTestCase):
    """The real repo is 4-bit affine; exercise the same load path."""

    def test_q4_round_trip(self):
        install_vendored_model_architectures()
        args = ModelArgs(**_TINY)
        weights = _tiny_weights(args)
        model = _load_mlx_model(args, weights)

        # Same shape predicate mlx-lm applies to a pre-quantized repo: only
        # modules whose checkpoint carries .scales get quantized (embedding,
        # lm_head and the router stay in the model dtype).
        def predicate(path, module):
            if not hasattr(module, "to_quantized"):
                return False
            return not (
                path in ("lm_head",)
                or "embed_tokens" in path
                or path.endswith(".gate")
            )

        nn.quantize(model, group_size=32, bits=4, class_predicate=predicate)
        expected = model(mx.array([_TOKENS], dtype=mx.int32), cache=model.make_cache())
        mx.eval(expected)

        with tempfile.TemporaryDirectory() as tmp:
            params = dict(tree_flatten(model.parameters()))
            mx.save_safetensors(str(Path(tmp) / "model.safetensors"), params)
            config = {
                "model_type": "minicpm5_moe",
                "architectures": ["MiniCPM5MoEForCausalLM"],
                **{
                    f.name: getattr(args, f.name)
                    for f in args.__dataclass_fields__.values()
                },
                "quantization": {"bits": 4, "group_size": 32, "mode": "affine"},
            }
            (Path(tmp) / "config.json").write_text(json.dumps(config))
            loaded, _ = load_model(Path(tmp))

        actual = loaded(mx.array([_TOKENS], dtype=mx.int32), cache=loaded.make_cache())
        mx.eval(actual)
        self.assertTrue(
            any("switch_mlp" in k and k.endswith(".scales") for k in params)
        )
        self.assertLess(float(mx.abs(actual - expected).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
