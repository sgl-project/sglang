"""Regression tests for pre-fused (gate_up_proj / qkv_proj) Qwen checkpoints.

A checkpoint that already ships pre-fused `gate_up_proj` / `qkv_proj` tensors must not
be remapped again to `gate_gate_up_proj` / `qkqkv_proj` by the stacked-params mapping
(see PR #53030). The original name must survive the mapping loop and be loaded intact,
while split weights whose mapped target is missing must still raise KeyError.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.qwen2_vl import Qwen2VLForConditionalGeneration  # noqa: E402
from sglang.srt.models.qwen3 import Qwen3ForCausalLM  # noqa: E402
from sglang.srt.models.qwen3_embedding import (  # noqa: E402
    Qwen3Model as Qwen3EmbeddingModel,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _StubParam:
    def __init__(self):
        self.shards = {}
        self.full = None

    def weight_loader(self, param, weight, *args):
        if args:
            param.shards[args[0]] = weight.clone()
        else:
            param.full = weight.clone()


def _run(cls, params, weights):
    config = SimpleNamespace(tie_word_embeddings=False)
    stub = SimpleNamespace(
        named_parameters=lambda *a, **k: list(params.items()),
        config=config,
        pp_group=SimpleNamespace(is_last_rank=True),
        model=SimpleNamespace(start_layer=0, end_layer=9999),
    )
    cls.load_weights(stub, weights)
    return params


def _assert_full(test, param, expected):
    test.assertIsNotNone(param.full, "pre-fused tensor was never loaded")
    test.assertTrue(torch.equal(param.full, expected))
    test.assertEqual(param.shards, {})


def _assert_sharded(test, param, shards, expected):
    test.assertEqual(set(param.shards), set(shards))
    test.assertTrue(
        torch.equal(torch.cat([param.shards[s] for s in shards], dim=0), expected)
    )


GATE_UP = "model.layers.0.mlp.gate_up_proj.weight"
QKV = "model.layers.0.self_attn.qkv_proj.weight"


class TestQwenPrefusedWeightLoading(CustomTestCase):
    def _check(self, cls, gate_up_key, qkv_key):
        fused = torch.arange(8.0).reshape(2, 4)
        param = _StubParam()
        _run(cls, {gate_up_key: param}, [(gate_up_key, fused)])
        _assert_full(self, param, fused)

        merged = _StubParam()
        _run(
            cls,
            {gate_up_key: merged},
            [
                (gate_up_key.replace("gate_up_proj", "gate_proj"), fused[0:1]),
                (gate_up_key.replace("gate_up_proj", "up_proj"), fused[1:2]),
            ],
        )
        _assert_sharded(self, merged, (0, 1), fused)

        qkv_fused = torch.arange(12.0).reshape(3, 4)
        param = _StubParam()
        _run(cls, {qkv_key: param}, [(qkv_key, qkv_fused)])
        _assert_full(self, param, qkv_fused)

        qkv = _StubParam()
        _run(
            cls,
            {qkv_key: qkv},
            [
                (qkv_key.replace("qkv_proj", "q_proj"), qkv_fused[0:1]),
                (qkv_key.replace("qkv_proj", "k_proj"), qkv_fused[1:2]),
                (qkv_key.replace("qkv_proj", "v_proj"), qkv_fused[2:3]),
            ],
        )
        _assert_sharded(self, qkv, ("q", "k", "v"), qkv_fused)

    def _check_missing_split_target_raises(self, cls):
        weight = torch.ones(2, 4)
        for split_name, expected_target in (
            ("model.layers.0.mlp.up_proj.weight", GATE_UP),
            ("model.layers.0.self_attn.v_proj.weight", QKV),
        ):
            with self.subTest(cls=cls.__name__, split_name=split_name):
                with self.assertRaises(KeyError) as ctx:
                    _run(cls, {}, [(split_name, weight)])
                self.assertEqual(ctx.exception.args[0], expected_target)

        # Extra GPTQ biases whose mapped parameter does not exist are still skipped.
        _run(cls, {}, [("model.layers.0.self_attn.q_proj.bias", torch.ones(4))])

    def test_qwen3(self):
        self._check(Qwen3ForCausalLM, GATE_UP, QKV)

    def test_qwen3_embedding(self):
        self._check(Qwen3EmbeddingModel, GATE_UP, QKV)

    def test_qwen2_vl(self):
        self._check(Qwen2VLForConditionalGeneration, GATE_UP, QKV)

    def test_missing_split_target_raises_key_error(self):
        for cls in (
            Qwen3ForCausalLM,
            Qwen3EmbeddingModel,
            Qwen2VLForConditionalGeneration,
        ):
            self._check_missing_split_target_raises(cls)


if __name__ == "__main__":
    unittest.main()
