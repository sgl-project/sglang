"""Regression tests for fused Qwen3-MoE checkpoint tensors skipped in #55479."""

import unittest
from itertools import product
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import (
    FusedMoE,
    FusedMoeWeightScaleSupported,
)
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_EXPERTS, INTERMEDIATE, HIDDEN = 4, 4, 5


def _make_model(params, start_layer=0, end_layer=3, *, quant_config=None):
    model = object.__new__(Qwen3MoeForCausalLM)
    model.config = SimpleNamespace(
        num_experts=NUM_EXPERTS, moe_intermediate_size=INTERMEDIATE, hidden_size=HIDDEN
    )
    model.quant_config = quant_config
    model.model = SimpleNamespace(start_layer=start_layer, end_layer=end_layer)
    model.named_parameters = lambda: iter(params.items())
    return model


def _expert_params(prefix, gate_up, down, field="weight"):
    calls = []

    def load(param, shard, target_name, *, shard_id, expert_id):
        calls.append((target_name, shard_id, expert_id))
        expert = param.data[expert_id]
        if shard_id != "w2":
            expert = expert.chunk(2, dim=0)[{"w1": 0, "w3": 1}[shard_id]]
        expert.copy_(shard)

    params = {}
    for name, source in (("w13", gate_up), ("w2", down)):
        param = torch.nn.Parameter(torch.full_like(source, -1), requires_grad=False)
        param.weight_loader = load
        params[f"{prefix}.{name}_{field}"] = param
    return params, calls


def _make_fused_moe(*, tp_size=1, ep_size=1, tp_rank=0, ep_rank=0):
    moe = object.__new__(FusedMoE)
    torch.nn.Module.__init__(moe)
    moe.moe_tp_size = tp_size
    moe.moe_tp_rank = tp_rank
    moe._expert_storage_rank = ep_rank
    moe._num_local_routed = NUM_EXPERTS // ep_size
    moe._has_fused_shared = False
    moe.uses_expert_location = False
    moe.use_presharded_weights = False
    moe.use_flashinfer_trtllm_moe = False
    moe.quant_config = moe.quant_method = moe.scheme = None
    moe.moe_runner_config = SimpleNamespace(is_gated=True)
    return moe


class TestQwen3MoeWeightLoading(CustomTestCase):
    def setUp(self):
        self.gate_up = torch.arange(
            NUM_EXPERTS * 2 * INTERMEDIATE * HIDDEN, dtype=torch.bfloat16
        ).reshape(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
        self.down = torch.arange(
            NUM_EXPERTS * HIDDEN * INTERMEDIATE, dtype=torch.bfloat16
        ).reshape(NUM_EXPERTS, HIDDEN, INTERMEDIATE)

    def _fused_weights(self, prefix, suffix=""):
        return [
            (f"{prefix}.gate_up_proj{suffix}", self.gate_up),
            (f"{prefix}.down_proj{suffix}", self.down),
        ]

    def _split_weights(self, prefix):
        return [
            (f"{prefix}.{expert_id}.{name}.weight", shard)
            for expert_id in range(NUM_EXPERTS)
            for name, shard in (
                ("gate_proj", self.gate_up[expert_id, :INTERMEDIATE]),
                ("up_proj", self.gate_up[expert_id, INTERMEDIATE:]),
                ("down_proj", self.down[expert_id]),
            )
        ]

    def test_fused_weights_match_split_weights_and_keep_dense_loading(self):
        fused = "model.layers.0.mlp.experts"
        split = "model.layers.1.mlp.experts"
        dense = "model.layers.2.mlp"
        split_weights = self._split_weights(split)

        for suffix in ("", ".weight"):
            with self.subTest(suffix=suffix):
                fused_params, calls = _expert_params(fused, self.gate_up, self.down)
                split_params, _ = _expert_params(split, self.gate_up, self.down)
                dense_gate_up = torch.zeros_like(self.gate_up[0])

                def load_dense(param, shard, shard_id):
                    param.chunk(2, dim=0)[shard_id].copy_(shard)

                dense_gate_up.weight_loader = load_dense
                model = _make_model(
                    {
                        **fused_params,
                        **split_params,
                        f"{dense}.gate_up_proj.weight": dense_gate_up,
                    }
                )
                model.load_weights(
                    self._fused_weights(fused, suffix)
                    + split_weights
                    + [
                        (f"{dense}.gate_proj.weight", self.gate_up[0, :INTERMEDIATE]),
                        (f"{dense}.up_proj.weight", self.gate_up[0, INTERMEDIATE:]),
                    ]
                )

                self.assertCountEqual(
                    calls,
                    [
                        (f"{fused}.{param}", shard_id, expert_id)
                        for expert_id in range(NUM_EXPERTS)
                        for param, shard_id in (
                            ("w13_weight", "w1"),
                            ("w13_weight", "w3"),
                            ("w2_weight", "w2"),
                        )
                    ],
                )
                for field, expected in (
                    ("w13_weight", self.gate_up),
                    ("w2_weight", self.down),
                ):
                    actual = fused_params[f"{fused}.{field}"].view(torch.uint8)
                    self.assertTrue(
                        torch.equal(
                            actual, split_params[f"{split}.{field}"].view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(actual, expected.view(torch.uint8)))
                self.assertTrue(torch.equal(dense_gate_up, self.gate_up[0]))

    def test_fused_weights_match_split_weights_on_every_tp_ep_rank(self):
        prefix = "model.layers.0.mlp.experts"
        gate, up = self.gate_up.split(INTERMEDIATE, dim=1)
        num_local_experts = NUM_EXPERTS // 2
        local_intermediate = INTERMEDIATE // 2
        for tp_rank, ep_rank in product(range(2), repeat=2):
            with self.subTest(tp_rank=tp_rank, ep_rank=ep_rank):
                moe = _make_fused_moe(
                    tp_size=2, ep_size=2, tp_rank=tp_rank, ep_rank=ep_rank
                )
                experts = slice(
                    ep_rank * num_local_experts, (ep_rank + 1) * num_local_experts
                )
                intermediate = slice(
                    tp_rank * local_intermediate, (tp_rank + 1) * local_intermediate
                )
                expected_gate_up = torch.cat(
                    (gate[experts, intermediate], up[experts, intermediate]), dim=1
                )
                expected_down = self.down[experts, :, intermediate]
                fused_params, _ = _expert_params(
                    prefix, expected_gate_up, expected_down
                )
                split_params, _ = _expert_params(
                    prefix, expected_gate_up, expected_down
                )
                for params, weights in (
                    (fused_params, self._fused_weights(prefix)),
                    (split_params, self._split_weights(prefix)),
                ):
                    for param in params.values():
                        param.weight_loader = moe.weight_loader
                    _make_model(params).load_weights(weights)

                for name, expected in (
                    (f"{prefix}.w13_weight", expected_gate_up),
                    (f"{prefix}.w2_weight", expected_down),
                ):
                    torch.testing.assert_close(
                        fused_params[name], split_params[name], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        fused_params[name], expected, rtol=0, atol=0
                    )

    def test_pipeline_layer_bounds_with_target_and_mtp_checkpoints(self):
        for root in ("model", "mtp"):
            with self.subTest(root=root):
                params = {}
                weights = []
                calls_by_layer = []
                for layer in range(3):
                    layer_params, calls = _expert_params(
                        f"model.layers.{layer}.mlp.experts", self.gate_up, self.down
                    )
                    params.update(layer_params)
                    calls_by_layer.append(calls)
                    weights.extend(
                        self._fused_weights(f"{root}.layers.{layer}.mlp.experts")
                    )

                model = _make_model(params, start_layer=1, end_layer=2)
                model.load_weights(weights, is_mtp=root == "mtp")

                self.assertEqual(calls_by_layer[0], [])
                self.assertEqual(calls_by_layer[2], [])
                for field, expected in (
                    ("w13_weight", self.gate_up),
                    ("w2_weight", self.down),
                ):
                    self.assertTrue(
                        torch.equal(
                            params[f"model.layers.1.mlp.experts.{field}"], expected
                        )
                    )

    def test_fused_weight_scales_follow_expert_shards(self):
        prefix = "model.layers.0.mlp.experts"
        block_gate_up, block_down = self.gate_up[..., :2], self.down[..., :2]
        for source_suffix, field, gate_up, down in (
            ("_scale_inv", "weight_scale_inv", block_gate_up, block_down),
            ("_scale", "weight_scale_inv", block_gate_up, block_down),
            ("_scale", "weight_scale", self.gate_up[..., :1], self.down[..., :1]),
        ):
            with self.subTest(
                source_suffix=source_suffix, field=field, ndim=gate_up.ndim
            ):
                params, _ = _expert_params(prefix, gate_up, down, field)
                model = _make_model(params)
                model.load_weights(
                    [
                        (f"{prefix}.gate_up_proj{source_suffix}", gate_up),
                        (f"{prefix}.down_proj{source_suffix}", down),
                    ]
                )
                self.assertTrue(torch.equal(params[f"{prefix}.w13_{field}"], gate_up))
                self.assertTrue(torch.equal(params[f"{prefix}.w2_{field}"], down))

    def test_fused_per_tensor_scales(self):
        prefix = "model.layers.0.mlp.experts"
        moe = _make_fused_moe()
        shared = torch.arange(1, NUM_EXPERTS + 1, dtype=torch.float32)
        shared_gate_up = torch.stack((shared, shared), dim=1)
        distinct_gate_up = torch.stack((shared, shared + NUM_EXPERTS), dim=1)
        down = shared + 2 * NUM_EXPERTS
        for gate_up, expected_gate_up in (
            (shared, shared_gate_up),
            (shared[:, None], shared_gate_up),
            (distinct_gate_up, distinct_gate_up),
        ):
            with self.subTest(gate_up_shape=tuple(gate_up.shape)):
                params, _ = _expert_params(
                    prefix, expected_gate_up, down, "weight_scale"
                )
                for param in params.values():
                    param.weight_loader = moe.weight_loader
                    param.quant_method = FusedMoeWeightScaleSupported.TENSOR.value
                _make_model(params).load_weights(
                    [
                        (f"{prefix}.gate_up_proj_scale", gate_up),
                        (f"{prefix}.down_proj_scale", down[:, None]),
                    ]
                )
                torch.testing.assert_close(
                    params[f"{prefix}.w13_weight_scale"], expected_gate_up
                )
                torch.testing.assert_close(params[f"{prefix}.w2_weight_scale"], down)

    def test_fused_per_channel_scales_align_trailing_singletons(self):
        prefix = "model.layers.0.mlp.experts"
        moe = _make_fused_moe()
        gate_up = self.gate_up[..., 0].float() + 1
        down = self.down[..., 0].float() + 1
        for source, expected in (
            ((gate_up, down), (gate_up[..., None], down[..., None])),
            ((gate_up[..., None], down[..., None]), (gate_up, down)),
        ):
            with self.subTest(source_rank=source[0].ndim):
                params, _ = _expert_params(prefix, *expected, "weight_scale")
                for param in params.values():
                    param.weight_loader = moe.weight_loader
                    param.quant_method = FusedMoeWeightScaleSupported.CHANNEL.value
                _make_model(params).load_weights(
                    [
                        (f"{prefix}.gate_up_proj_scale", source[0]),
                        (f"{prefix}.down_proj_scale", source[1]),
                    ]
                )
                torch.testing.assert_close(
                    params[f"{prefix}.w13_weight_scale"], expected[0]
                )
                torch.testing.assert_close(
                    params[f"{prefix}.w2_weight_scale"], expected[1]
                )

    def test_malformed_fused_experts_raise_before_loading(self):
        prefix = "model.layers.0.mlp.experts"
        params, calls = _expert_params(prefix, self.gate_up, self.down)
        model = _make_model(params)
        for name, malformed in (
            ("gate_up_proj", self.gate_up[0]),
            ("gate_up_proj", self.gate_up[:, :0]),
            ("gate_up_proj", self.gate_up[:, :-1]),
            ("down_proj", self.down[:-1]),
        ):
            with self.subTest(name=name, shape=malformed.shape):
                with self.assertRaisesRegex(ValueError, name):
                    model.load_weights([(f"{prefix}.{name}", malformed)])
                self.assertEqual(calls, [])

    def test_fused_logical_shape_mismatch_rejected_before_loading(self):
        """Reject undersized checkpoint weights before they can be loaded as padding."""
        prefix = "model.layers.0.mlp.experts"
        moe = _make_fused_moe()
        for name, malformed in (
            ("gate_up_proj", self.gate_up[:, :-2]),
            ("down_proj", self.down[..., :-1]),
            ("gate_up_proj", self.gate_up[..., :-1]),
            ("down_proj", self.down[:, :-1]),
        ):
            with self.subTest(name=name, shape=malformed.shape):
                params, _ = _expert_params(prefix, self.gate_up, self.down)
                for param in params.values():
                    param.weight_loader = moe.weight_loader
                with self.assertRaisesRegex(ValueError, name):
                    _make_model(params).load_weights([(f"{prefix}.{name}", malformed)])
                for param in params.values():
                    self.assertTrue(torch.all(param == -1))

    def test_valid_fused_checkpoint_loads_into_padded_runtime_buffer(self):
        prefix = "model.layers.0.mlp.experts"
        moe = _make_fused_moe()
        padded = INTERMEDIATE + 2
        params, _ = _expert_params(
            prefix,
            self.gate_up.new_empty((NUM_EXPERTS, 2 * padded, HIDDEN)),
            self.down.new_empty((NUM_EXPERTS, HIDDEN, padded)),
        )
        for param in params.values():
            param.weight_loader = moe.weight_loader
        _make_model(params).load_weights(self._fused_weights(prefix))

        gate, up = params[f"{prefix}.w13_weight"].chunk(2, dim=1)
        expected_gate, expected_up = self.gate_up.chunk(2, dim=1)
        down = params[f"{prefix}.w2_weight"]
        self.assertTrue(torch.equal(gate[:, :INTERMEDIATE], expected_gate))
        self.assertTrue(torch.equal(up[:, :INTERMEDIATE], expected_up))
        self.assertTrue(torch.equal(down[..., :INTERMEDIATE], self.down))
        self.assertTrue(torch.all(gate[:, INTERMEDIATE:] == 0))
        self.assertTrue(torch.all(up[:, INTERMEDIATE:] == 0))
        self.assertTrue(torch.all(down[..., INTERMEDIATE:] == 0))

    def test_quantized_fused_weights_skip_unquantized_shape_guard(self):
        prefix = "model.layers.0.mlp.experts"
        moe = _make_fused_moe()
        gate_up = self.gate_up[..., : HIDDEN // 2].to(torch.uint8)
        down = self.down[..., : INTERMEDIATE // 2].to(torch.uint8)
        params, _ = _expert_params(prefix, gate_up, down)
        for param in params.values():
            param.weight_loader = moe.weight_loader
        _make_model(params, quant_config=object()).load_weights(
            [(f"{prefix}.gate_up_proj", gate_up), (f"{prefix}.down_proj", down)]
        )
        self.assertTrue(torch.equal(params[f"{prefix}.w13_weight"], gate_up))
        self.assertTrue(torch.equal(params[f"{prefix}.w2_weight"], down))

    def test_malformed_fused_scales_raise_before_loading(self):
        prefix = "model.layers.0.mlp.experts"
        odd_gate_up = self.gate_up[:, :-1, :1]
        params, calls = _expert_params(
            prefix, odd_gate_up, self.down[..., 0], "weight_scale"
        )
        model = _make_model(params)
        for name, malformed in (
            ("gate_up_proj_scale", odd_gate_up),
            ("gate_up_proj_scale", self.gate_up[:, :0, :1]),
            ("gate_up_proj_scale", self.gate_up[:-1, :, :1]),
            ("down_proj_scale", torch.tensor(1.0)),
            ("down_proj_scale", self.down),
        ):
            with self.subTest(name=name, shape=malformed.shape):
                with self.assertRaisesRegex(ValueError, name):
                    model.load_weights([(f"{prefix}.{name}", malformed)])
                self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
