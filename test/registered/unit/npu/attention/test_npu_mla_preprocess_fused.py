"""Unit tests for NPUFusedMLAPreprocess."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.quantization  # noqa: F401  (circular import guard)
from sglang.srt.hardware_backend.npu.attention import mla_preprocess as mod
from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
    NPUFusedMLAPreprocess,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

_K = 32
_Q_LORA_RANK = 32
_KV_LORA_RANK = 16
_QK_NOPE = 16
_QK_ROPE = 16
_QK_HEAD_DIM = _QK_NOPE + _QK_ROPE
_NUM_HEADS = 2
_MLO = _Q_LORA_RANK + _KV_LORA_RANK + _QK_ROPE


class _CallableLinear:
    """Forward proxy for a quantized linear layer."""

    def __init__(self, output_fn, **attrs):
        self._output_fn = output_fn
        for key, value in attrs.items():
            setattr(self, key, value)

    def __call__(self, hidden_states):
        return (self._output_fn(hidden_states),)


def _rope_emb(num_positions=16):
    # get_sin_cos chunks the table into cos/sin and doubles them, so the table
    # is one rope dim wide.
    cos_sin_cache = torch.randn(num_positions, _QK_ROPE)
    return SimpleNamespace(cos_sin_cache=cos_sin_cache)


def _build(rotary_emb=None, layer_id=0, q_a_bias=False):
    qkv_a_proj = SimpleNamespace(
        weight=torch.randn(_K, _MLO, dtype=torch.bfloat16),
        input_offset=torch.zeros(_MLO, dtype=torch.int32),
        deq_scale=torch.randn(_MLO, dtype=torch.float32),
        quant_bias=torch.randint(-4, 4, (_MLO,), dtype=torch.int32),
        input_scale=torch.tensor(1.0),
        quant_method=object(),
        input_size=_K,
    )
    q_b_proj = SimpleNamespace(
        weight=torch.randn(
            _Q_LORA_RANK, _NUM_HEADS * _QK_HEAD_DIM, dtype=torch.bfloat16
        ),
        input_offset=torch.zeros(_NUM_HEADS * _QK_HEAD_DIM, dtype=torch.int32),
        deq_scale=torch.randn(_NUM_HEADS * _QK_HEAD_DIM, dtype=torch.float32),
        quant_bias=torch.randint(
            -4, 4, (_NUM_HEADS * _QK_HEAD_DIM,), dtype=torch.int32
        ),
        input_scale=torch.tensor(1.0),
        quant_method=object(),
        input_size=_Q_LORA_RANK,
    )
    q_a_layernorm = SimpleNamespace(
        weight=torch.ones(_Q_LORA_RANK),
        variance_epsilon=1e-6,
    )
    if q_a_bias:
        q_a_layernorm.bias = torch.zeros(_Q_LORA_RANK)
    kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(_KV_LORA_RANK),
        variance_epsilon=1e-6,
        hidden_size=_KV_LORA_RANK,
    )
    return NPUFusedMLAPreprocess(
        fused_qkv_a_proj_with_mqa=qkv_a_proj,
        q_a_layernorm=q_a_layernorm,
        kv_a_layernorm=kv_a_layernorm,
        q_b_proj=q_b_proj,
        w_kc=torch.randn(_NUM_HEADS, _QK_NOPE, _KV_LORA_RANK, dtype=torch.bfloat16),
        rotary_emb=rotary_emb if rotary_emb is not None else _rope_emb(),
        layer_id=layer_id,
        num_local_heads=_NUM_HEADS,
        qk_nope_head_dim=_QK_NOPE,
        qk_rope_head_dim=_QK_ROPE,
        v_head_dim=_QK_NOPE,
    )


def _projections():
    qkv_a_proj = _CallableLinear(
        lambda x: torch.zeros(x.shape[0], _MLO, dtype=torch.bfloat16)
    )
    q_b_proj = _CallableLinear(
        lambda x: torch.zeros(
            x.shape[0],
            _NUM_HEADS * _QK_HEAD_DIM,
            dtype=torch.bfloat16,
        )
    )
    return qkv_a_proj, q_b_proj


def _kv_pool():
    k_cache = torch.zeros(4, 8, 1, _KV_LORA_RANK)
    v_cache = torch.zeros(4, 8, 1, _QK_ROPE)
    pool = SimpleNamespace(get_kv_buffer=lambda layer_id: (k_cache, v_cache))
    backend = SimpleNamespace(
        page_size=8,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE,
    )
    return pool, backend


def _batch(num_tokens=2):
    return SimpleNamespace(out_cache_loc=torch.arange(num_tokens, dtype=torch.int64))


class TestPreprocessWeights(CustomTestCase):
    def test_builds_nz_projection_weights(self):
        module = _build()
        hidden_states = torch.zeros(1, _K, dtype=torch.bfloat16)

        module.preprocess_weights(hidden_states)

        self.assertEqual(tuple(module.dummy.shape), (_K,))
        self.assertEqual(module.qkv_a_proj_input_offset.dtype, torch.int8)
        # matmul_0 weight: [K, MLO] -> transdata [1, 1, 64, 32].
        self.assertEqual(tuple(module.qkv_a_proj_weight_nz.shape), (1, 1, 64, 32))
        self.assertEqual(tuple(module.qkv_a_proj_deq_scale_kvq.shape), (_MLO,))
        self.assertEqual(tuple(module.qkv_a_proj_quant_bias_kvq.shape), (_MLO,))
        # matmul_1 weight: [Q_LORA_RANK, H * qk_head_dim] -> [1, 1, 64, 32].
        self.assertEqual(tuple(module.q_b_proj_weight_nz.shape), (1, 1, 64, 32))
        self.assertEqual(
            tuple(module.q_b_proj_deq_scale.shape), (_NUM_HEADS * _QK_HEAD_DIM,)
        )
        self.assertEqual(
            tuple(module.q_b_proj_quant_bias.shape), (_NUM_HEADS * _QK_HEAD_DIM,)
        )


class TestForwardAbsorbPrepare(CustomTestCase):
    def _forward(self, module, num_tokens=2):
        pool, backend = _kv_pool()
        with (
            patch.object(mod, "get_token_to_kv_pool", return_value=pool),
            patch.object(mod, "get_attn_backend", return_value=backend),
            patch.object(mod, "is_fia_nz", return_value=False),
            patch.object(
                mod,
                "interleave_rope",
                MagicMock(side_effect=lambda q, c, s: q),
                create=True,
            ) as rope,
            patch.object(
                mod,
                "kv_rmsnorm_rope_cache",
                MagicMock(
                    side_effect=lambda *a, **kw: ("k_rope", "k_nope", None, None)
                ),
                create=True,
            ) as cache,
        ):
            result = module.forward_absorb_prepare_npu_rms_norm_cache(
                positions=torch.arange(num_tokens),
                hidden_states=torch.zeros(num_tokens, _K, dtype=torch.bfloat16),
                forward_batch=_batch(num_tokens),
                zero_allocator="zero",
            )
        return result, rope, cache

    def test_layer_zero_caches_rope_table(self):
        module = _build(layer_id=0)
        module.q_a_layernorm = lambda x: x
        module.qkv_a_proj, module.q_b_proj = _projections()

        result, rope, cache = self._forward(module)
        q_pe, k_rope, q_nope, k_nope, forward_batch, zero_allocator, positions = result

        self.assertEqual(tuple(q_nope.shape), (2, _NUM_HEADS, _KV_LORA_RANK))
        self.assertEqual(tuple(q_pe.shape), (2, _NUM_HEADS, _QK_ROPE))
        self.assertEqual((k_rope, k_nope), ("k_rope", "k_nope"))
        self.assertEqual(zero_allocator, "zero")
        self.assertEqual(tuple(module.rotary_emb.cos_cached.shape), (2, _QK_ROPE))
        self.assertEqual(tuple(module.rotary_emb.sin_cache.shape), (2, _QK_ROPE))
        rope.assert_called_once()
        self.assertEqual(cache.call_args.kwargs["cache_mode"], "PA_BNSD")

    def test_later_layer_reuses_cached_rope_table(self):
        module = _build(layer_id=3)
        module.rotary_emb.cos_cached = torch.zeros(2, _QK_ROPE)
        module.rotary_emb.sin_cache = torch.zeros(2, _QK_ROPE)
        module.q_a_layernorm = lambda x: x
        module.qkv_a_proj, module.q_b_proj = _projections()

        _, rope, _ = self._forward(module)

        rope.assert_called_once()
        cos = rope.call_args.args[1]
        self.assertEqual(tuple(cos.shape), (2, 1, 1, _QK_ROPE))
        self.assertTrue(bool((cos == 0).all().item()))


class TestForwardMlapo(CustomTestCase):
    def _module(self, *, q_a_bias=False, has_weights=True):
        module = _build(q_a_bias=q_a_bias)
        module.has_preprocess_weights = has_weights
        module.dummy = torch.zeros(_K, dtype=torch.bfloat16)
        module.qkv_a_proj_weight_nz = torch.zeros(1, 1, 64, 32)
        module.qkv_a_proj_deq_scale_kvq = torch.zeros(_MLO)
        module.q_b_proj_weight_nz = torch.zeros(1, 1, 64, 32)
        module.q_b_proj_deq_scale = torch.zeros(_NUM_HEADS * _QK_HEAD_DIM)
        module.q_b_proj_quant_bias = torch.zeros(
            _NUM_HEADS * _QK_HEAD_DIM, dtype=torch.int32
        )
        module.qkv_a_proj_quant_bias_kvq = torch.zeros(_MLO)
        module.qkv_a_proj_input_offset = torch.zeros(_MLO, dtype=torch.int8)
        module.q_b_proj_input_offset = torch.zeros(
            _NUM_HEADS * _QK_HEAD_DIM, dtype=torch.int8
        )
        return module

    def _run(self, module, *, fia_nz, num_tokens=2):
        pool, _ = _kv_pool()
        recorded = {"args": (), "kwargs": {}}

        def fake_mla_preprocess(*args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs

        if not module.has_preprocess_weights:
            module.preprocess_weights = lambda hidden_states: recorded.update(
                preprocessed=True
            )
        with (
            patch.object(mod, "get_token_to_kv_pool", return_value=pool),
            patch.object(mod, "is_fia_nz", return_value=fia_nz),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": SimpleNamespace(),
                    "sgl_kernel_npu.operators": SimpleNamespace(),
                    "sgl_kernel_npu.operators.attention": SimpleNamespace(
                        mla_preprocess=fake_mla_preprocess
                    ),
                },
            ),
        ):
            result = module.forward_mlapo(
                positions=torch.arange(num_tokens),
                hidden_states=torch.zeros(num_tokens, _K, dtype=torch.bfloat16),
                forward_batch=_batch(num_tokens),
                zero_allocator="zero",
            )
        return result, recorded

    def test_calls_mlapo_with_plain_cache(self):
        module = self._module()
        result, recorded = self._run(module, fia_nz=False)

        q_rope, v_cache, q_nope, k_cache, _, zero_allocator, _ = result
        self.assertEqual(tuple(q_nope.shape), (2, _NUM_HEADS, _KV_LORA_RANK))
        self.assertEqual(tuple(q_rope.shape), (2, _NUM_HEADS, _QK_ROPE))
        self.assertEqual(zero_allocator, "zero")
        self.assertEqual(recorded["kwargs"]["cache_mode"], "krope_ctkv")
        self.assertEqual(recorded["kwargs"]["quant_mode"], "per_tensor_quant_asymm")
        self.assertIs(recorded["args"][6], module.dummy)
        self.assertEqual(tuple(recorded["args"][14].shape), (4, 8, 1, _QK_ROPE))

    def test_calls_mlapo_with_nz_cache_and_norm_bias(self):
        module = self._module(q_a_bias=True)
        result, recorded = self._run(module, fia_nz=True)

        _, v_cache, _, k_cache, _, _, _ = result
        self.assertEqual(tuple(k_cache.shape), (4, 8, 1, _KV_LORA_RANK))
        self.assertEqual(tuple(v_cache.shape), (4, 8, 1, _QK_ROPE))
        self.assertEqual(recorded["kwargs"]["cache_mode"], "nzcache")
        self.assertEqual(tuple(recorded["args"][13].shape), (4, 1, 8, 16))
        self.assertEqual(tuple(recorded["args"][14].shape), (4, 1, 8, 16))
        self.assertIs(recorded["args"][6], module.q_a_layernorm.bias)

    def test_processes_unprepared_weights_first(self):
        module = self._module(has_weights=False)
        _, recorded = self._run(module, fia_nz=False)

        self.assertTrue(recorded.get("preprocessed"))
        self.assertTrue(module.has_preprocess_weights)


if __name__ == "__main__":
    unittest.main()
