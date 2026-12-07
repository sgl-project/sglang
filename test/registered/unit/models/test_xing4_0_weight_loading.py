"""Unit tests for Xing4_0 checkpoint weight loading."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.xing4_0 import Xing4_0Config  # noqa: E402
from sglang.srt.models.xing4_0 import Xing4_0ForCausalLM  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _tiny_config() -> Xing4_0Config:
    return Xing4_0Config(
        architectures=["Xing4_0ForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        vocab_size=64,
        max_position_embeddings=64,
        n_routed_experts=2,
        first_k_dense_replace=2,
        hc_mult=2,
        rope_scaling={},
    )


def _pp_group(pp_rank: int, pp_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        rank_in_group=pp_rank,
        world_size=pp_size,
        is_first_rank=(pp_rank == 0),
        is_last_rank=(pp_rank == pp_size - 1),
    )


def _mhc_tensors(cfg: Xing4_0Config, fill: float) -> dict[str, torch.Tensor]:
    n = cfg.hc_mult
    out_features = n * n + 2 * n
    return {
        "hc_fn": torch.full((out_features, n * cfg.hidden_size), fill),
        "hc_scale": torch.full((3,), fill),
        "hc_base": torch.full((out_features,), fill),
    }


class TestXing4_0PipelineWeightLoading(CustomTestCase):
    def setUp(self):
        super().setUp()
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )

    def test_pp_load_weights_skips_out_of_stage_mhc_weights(self):
        """mHC keys of a layer on the other PP stage are skipped, not raised."""
        cfg = _tiny_config()
        for pp_rank in (0, 1):
            for hc_prefix in ("model.", ""):
                with (
                    self.subTest(pp_rank=pp_rank, hc_prefix=hc_prefix),
                    published_topology(pp_size=2, ranks=dict(world_rank=pp_rank)),
                    get_parallel().override(pp_group=_pp_group(pp_rank, 2)),
                ):
                    model = Xing4_0ForCausalLM(cfg)
                    self.assertEqual(
                        (model.start_layer, model.end_layer), (pp_rank, pp_rank + 1)
                    )

                    local_hc = _mhc_tensors(cfg, 0.5)
                    remote_hc = _mhc_tensors(cfg, 0.25)
                    remote_layer = 1 - pp_rank
                    self.assertNotIn(
                        f"{hc_prefix}layers.{remote_layer}.ffn_hc.hc_fn",
                        dict(model.named_parameters()),
                    )
                    if pp_rank == 0:
                        normal_name = "model.embed_tokens.weight"
                        normal = torch.full((cfg.vocab_size, cfg.hidden_size), 0.75)
                    else:
                        normal_name = "model.norm.weight"
                        normal = torch.full((cfg.hidden_size,), 0.75)

                    weights = [
                        (f"{hc_prefix}layers.{pp_rank}.attn_hc.{name}", tensor)
                        for name, tensor in local_hc.items()
                    ]
                    weights += [
                        (f"{hc_prefix}layers.{remote_layer}.ffn_hc.{name}", tensor)
                        for name, tensor in remote_hc.items()
                    ]
                    weights.append((normal_name, normal))

                    model.load_weights(weights)

                    attn_hc = model.model.layers[pp_rank].attn_hc
                    for name, expected in local_hc.items():
                        torch.testing.assert_close(
                            getattr(attn_hc, name).detach(), expected
                        )
                    torch.testing.assert_close(
                        model.get_parameter(normal_name).detach(), normal
                    )

    def test_local_stage_unknown_mhc_weight_raises(self):
        """An unknown mHC key inside the local PP stage still raises."""
        cfg = _tiny_config()
        with (
            published_topology(pp_size=2, ranks=dict(world_rank=0)),
            get_parallel().override(pp_group=_pp_group(0, 2)),
        ):
            model = Xing4_0ForCausalLM(cfg)
            with self.assertRaisesRegex(
                ValueError, r"mHC weight 'model\.layers\.0\.attn_hc\.unexpected'"
            ):
                model.load_weights(
                    [("model.layers.0.attn_hc.unexpected", torch.ones(1))]
                )

    def test_pp1_out_of_model_mhc_weight_raises(self):
        """Without PP a layer id past the last layer still raises."""
        cfg = _tiny_config()
        with (
            published_topology(pp_size=1, ranks=dict(world_rank=0)),
            get_parallel().override(pp_group=_pp_group(0, 1)),
        ):
            model = Xing4_0ForCausalLM(cfg)
            with self.assertRaisesRegex(
                ValueError, r"mHC weight 'model\.layers\.2\.attn_hc\.hc_fn'"
            ):
                model.load_weights([("model.layers.2.attn_hc.hc_fn", torch.ones(1))])


if __name__ == "__main__":
    unittest.main()
