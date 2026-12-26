"""Unit tests for fused gate_up_proj (w1/w3) + SiluAndMul in LFM2 dense MLP."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.configs.lfm2 import Lfm2Config
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
from sglang.srt.models.lfm2 import (
    Lfm2BidirectionalModel,
    Lfm2ForCausalLM,
    Lfm2MLP,
)
from sglang.srt.models.lfm2_vl import Lfm2VlForConditionalGeneration
from sglang.srt.runtime_context import SpawnRanks, get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_config(
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    block_auto_adjust_ff_dim: bool = False,
    block_ffn_dim_multiplier: float = 1.0,
    block_multiple_of: int = 32,
) -> Lfm2Config:
    return Lfm2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        layer_types=["conv", "full_attention"],
        conv_L_cache=3,
        conv_bias=False,
        block_auto_adjust_ff_dim=block_auto_adjust_ff_dim,
        block_ffn_dim_multiplier=block_ffn_dim_multiplier,
        block_multiple_of=block_multiple_of,
        tie_embedding=True,
    )


def _publish_rank(tp_size: int = 1, tp_rank: int = 0) -> None:
    reset_context()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    publish(
        ServerArgs(model_path="dummy", device=device, tp_size=tp_size),
        role="test",
        ranks=SpawnRanks(world_rank=tp_rank),
    )
    parallel = get_parallel()
    parallel.tp_group.cpu_group = None
    parallel.attn_tp_group.cpu_group = None
    parallel.override_permanently(
        pp_group=SimpleNamespace(
            is_first_rank=True,
            is_last_rank=True,
            rank_in_group=0,
            world_size=1,
        )
    )


def _make_hf_weights(
    config: Lfm2Config,
    *,
    prefix: str = "model.",
    fused_gate_up: bool = False,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    h = config.hidden_size
    inter = config.intermediate_size
    head_dim = h // config.num_attention_heads
    kv_dim = config.num_key_value_heads * head_dim

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    weights: dict[str, torch.Tensor] = {
        f"{prefix}embed_tokens.weight": rand(config.vocab_size, h),
        f"{prefix}embedding_norm.weight": torch.ones(h, dtype=torch.float32),
    }
    for i, layer_type in enumerate(config.layer_types):
        lp = f"{prefix}layers.{i}."
        weights[f"{lp}operator_norm.weight"] = torch.ones(h, dtype=torch.float32)
        weights[f"{lp}ffn_norm.weight"] = torch.ones(h, dtype=torch.float32)
        if layer_type == "full_attention":
            weights[f"{lp}self_attn.q_proj.weight"] = rand(h, h)
            weights[f"{lp}self_attn.k_proj.weight"] = rand(kv_dim, h)
            weights[f"{lp}self_attn.v_proj.weight"] = rand(kv_dim, h)
            weights[f"{lp}self_attn.out_proj.weight"] = rand(h, h)
            weights[f"{lp}self_attn.q_layernorm.weight"] = torch.ones(
                head_dim, dtype=torch.float32
            )
            weights[f"{lp}self_attn.k_layernorm.weight"] = torch.ones(
                head_dim, dtype=torch.float32
            )
        else:
            weights[f"{lp}conv.in_proj.weight"] = rand(3 * h, h)
            weights[f"{lp}conv.out_proj.weight"] = rand(h, h)
            weights[f"{lp}conv.conv.weight"] = rand(h, 1, int(config.conv_L_cache))

        w1 = rand(inter, h)
        w3 = rand(inter, h)
        if fused_gate_up:
            weights[f"{lp}feed_forward.gate_up_proj.weight"] = torch.cat(
                [w1, w3], dim=0
            )
        else:
            weights[f"{lp}feed_forward.w1.weight"] = w1
            weights[f"{lp}feed_forward.w3.weight"] = w3
        weights[f"{lp}feed_forward.w2.weight"] = rand(h, inter)
    return weights


class TestLfm2MlpFusion(CustomTestCase):
    def tearDown(self) -> None:
        reset_context()
        super().tearDown()

    def test_mlp_forward_parity_tp1(self) -> None:
        _publish_rank(tp_size=1, tp_rank=0)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        for auto_adjust, expected_inter in ((False, 128), (True, 96)):
            with self.subTest(auto_adjust=auto_adjust):
                cfg = _make_config(
                    hidden_size=64,
                    intermediate_size=128,
                    block_auto_adjust_ff_dim=auto_adjust,
                    block_ffn_dim_multiplier=1.0,
                    block_multiple_of=32,
                )
                mlp = Lfm2MLP(cfg).to(device=device, dtype=dtype)
                self.assertEqual(
                    tuple(mlp.gate_up_proj.weight.shape),
                    (2 * expected_inter, cfg.hidden_size),
                )
                self.assertEqual(
                    tuple(mlp.w2.weight.shape),
                    (cfg.hidden_size, expected_inter),
                )

                gen = torch.Generator().manual_seed(7)
                w1 = (
                    torch.randn(expected_inter, cfg.hidden_size, generator=gen) * 0.1
                ).to(device=device, dtype=dtype)
                w3 = (
                    torch.randn(expected_inter, cfg.hidden_size, generator=gen) * 0.1
                ).to(device=device, dtype=dtype)
                w2 = (
                    torch.randn(cfg.hidden_size, expected_inter, generator=gen) * 0.1
                ).to(device=device, dtype=dtype)
                mlp.gate_up_proj.weight.weight_loader(mlp.gate_up_proj.weight, w1, 0)
                mlp.gate_up_proj.weight.weight_loader(mlp.gate_up_proj.weight, w3, 1)
                mlp.w2.weight.weight_loader(mlp.w2.weight, w2)

                x = (torch.randn(16, cfg.hidden_size, generator=gen) * 0.1).to(
                    device=device, dtype=dtype
                )
                with torch.no_grad():
                    out = mlp(x)
                    ref = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)

                tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
                torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    def test_causal_lm_weight_loading_complete_and_packed(self) -> None:
        _publish_rank(tp_size=1, tp_rank=0)
        cfg = _make_config()

        for fused_gate_up in (False, True):
            with self.subTest(fused_gate_up=fused_gate_up):
                model = Lfm2ForCausalLM(cfg)
                weights = _make_hf_weights(
                    cfg, prefix="model.", fused_gate_up=fused_gate_up, seed=11
                )
                loaded = model.load_weights(weights.items())
                expected = set(dict(model.named_parameters()).keys())
                self.assertEqual(loaded, expected)

                for i in range(cfg.num_hidden_layers):
                    gu = model.model.layers[i].feed_forward.gate_up_proj.weight
                    if fused_gate_up:
                        expected_gu = weights[
                            f"model.layers.{i}.feed_forward.gate_up_proj.weight"
                        ]
                    else:
                        expected_gu = torch.cat(
                            [
                                weights[f"model.layers.{i}.feed_forward.w1.weight"],
                                weights[f"model.layers.{i}.feed_forward.w3.weight"],
                            ],
                            dim=0,
                        )
                    self.assertTrue(torch.equal(gu, expected_gu))

    def test_bidirectional_encoder_weight_loading_complete_and_packed(self) -> None:
        _publish_rank(tp_size=1, tp_rank=0)
        cfg = _make_config()
        encoder = Lfm2BidirectionalModel(cfg)
        weights = _make_hf_weights(cfg, prefix="", fused_gate_up=False, seed=13)

        loaded = encoder.load_weights(weights.items())
        expected = set(dict(encoder.named_parameters()).keys())
        self.assertEqual(loaded, expected)

        for i in range(cfg.num_hidden_layers):
            gu = encoder.layers[i].feed_forward.gate_up_proj.weight
            w1 = weights[f"layers.{i}.feed_forward.w1.weight"]
            w3 = weights[f"layers.{i}.feed_forward.w3.weight"]
            self.assertTrue(torch.equal(gu[: cfg.intermediate_size], w1))
            self.assertTrue(torch.equal(gu[cfg.intermediate_size :], w3))

    def test_tp_sharding_loader_and_forward_equivalence(self) -> None:
        cfg = _make_config(hidden_size=64, intermediate_size=128)
        tp_size = 2
        half = cfg.intermediate_size // tp_size
        causal_weights = _make_hf_weights(cfg, prefix="model.", seed=23)
        enc_weights = _make_hf_weights(cfg, prefix="", seed=29)

        gen = torch.Generator().manual_seed(31)
        x = torch.randn(8, cfg.hidden_size, generator=gen, dtype=torch.float32) * 0.1
        w1_l0 = causal_weights["model.layers.0.feed_forward.w1.weight"]
        w3_l0 = causal_weights["model.layers.0.feed_forward.w3.weight"]
        w2_l0 = causal_weights["model.layers.0.feed_forward.w2.weight"]
        ref_out = F.linear(F.silu(F.linear(x, w1_l0)) * F.linear(x, w3_l0), w2_l0)

        partial_outs = []
        for rank in range(tp_size):
            _publish_rank(tp_size=tp_size, tp_rank=rank)
            sl = slice(rank * half, (rank + 1) * half)

            # Causal LM loader shards w1 (shard_id=0) and w3 (shard_id=1) per TP rank
            causal = Lfm2ForCausalLM(cfg)
            loaded = causal.load_weights(causal_weights.items())
            self.assertEqual(loaded, set(dict(causal.named_parameters()).keys()))
            for i in range(cfg.num_hidden_layers):
                gu = causal.model.layers[i].feed_forward.gate_up_proj.weight
                self.assertEqual(tuple(gu.shape), (2 * half, cfg.hidden_size))
                self.assertTrue(
                    torch.equal(
                        gu[:half],
                        causal_weights[f"model.layers.{i}.feed_forward.w1.weight"][sl],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        gu[half:],
                        causal_weights[f"model.layers.{i}.feed_forward.w3.weight"][sl],
                    )
                )

            # Compute this TP rank partial output before all-reduce
            mlp0 = causal.model.layers[0].feed_forward
            with torch.no_grad():
                gu_local = F.linear(x, mlp0.gate_up_proj.weight)
                act_local = mlp0.act_fn.forward_native(gu_local)
                partial_outs.append(F.linear(act_local, mlp0.w2.weight))

            # Bidirectional encoder loader shards w1/w3 identically
            enc = Lfm2BidirectionalModel(cfg)
            loaded_enc = enc.load_weights(enc_weights.items())
            self.assertEqual(loaded_enc, set(dict(enc.named_parameters()).keys()))
            for i in range(cfg.num_hidden_layers):
                gu = enc.layers[i].feed_forward.gate_up_proj.weight
                self.assertEqual(tuple(gu.shape), (2 * half, cfg.hidden_size))
                self.assertTrue(
                    torch.equal(
                        gu[:half],
                        enc_weights[f"layers.{i}.feed_forward.w1.weight"][sl],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        gu[half:],
                        enc_weights[f"layers.{i}.feed_forward.w3.weight"][sl],
                    )
                )

        reduced = sum(partial_outs)
        torch.testing.assert_close(reduced, ref_out, atol=1e-5, rtol=1e-5)

    def test_packed_modules_mapping_quantization_ignore_resolution(self) -> None:
        expected_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["w1", "w3"],
        }
        for cls in (
            Lfm2ForCausalLM,
            Lfm2BidirectionalModel,
            Lfm2VlForConditionalGeneration,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertEqual(cls.packed_modules_mapping, expected_mapping)

        ignore = [
            "model.layers.0.feed_forward.w1",
            "model.layers.0.feed_forward.w3",
            "model.layers.0.feed_forward.w2",
        ]
        mapping = Lfm2ForCausalLM.packed_modules_mapping
        self.assertTrue(
            should_ignore_layer(
                "model.layers.0.feed_forward.gate_up_proj",
                ignore=ignore,
                fused_mapping=mapping,
            )
        )
        self.assertFalse(
            should_ignore_layer(
                "model.layers.1.feed_forward.gate_up_proj",
                ignore=ignore,
                fused_mapping=mapping,
            )
        )
        with self.assertRaisesRegex(ValueError, "same scheme"):
            should_ignore_layer(
                "model.layers.0.feed_forward.gate_up_proj",
                ignore=["model.layers.0.feed_forward.w1"],
                fused_mapping=mapping,
            )

        quant_config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "format": "pack-quantized",
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 4,
                            "type": "int",
                            "symmetric": True,
                            "strategy": "group",
                            "group_size": 128,
                            "dynamic": False,
                        },
                        "input_activations": None,
                    }
                },
                "ignore": ignore,
            }
        )
        quant_config.update_packed_modules_mapping(mapping)
        self.assertIsNone(
            quant_config.get_scheme_dict(
                torch.nn.Linear(1, 1), "model.layers.0.feed_forward.gate_up_proj"
            )
        )
        self.assertIsNotNone(
            quant_config.get_scheme_dict(
                torch.nn.Linear(1, 1), "model.layers.1.feed_forward.gate_up_proj"
            )
        )


if __name__ == "__main__":
    unittest.main()
