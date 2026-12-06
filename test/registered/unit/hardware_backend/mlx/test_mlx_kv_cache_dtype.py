"""Unit tests for the MLX ``--kv-cache-dtype`` override.

The MLX backend used to infer the attention-KV dtype from the weights and
ignore ``--kv-cache-dtype`` entirely, so a float32-scales checkpoint (e.g.
the MiniCPM5 MoE 4bit export) paid 2x pool bytes per token with no way to
halve it.  The override now:

- resolves the CLI value to an MLX float dtype (fp8/int8 have no Apple
  Silicon kernels and must fail loudly instead of falling back);
- overrides the inferred dtype in ``_get_attn_config``, which sizes the
  pool, so the same memory budget holds twice as many tokens;
- makes the caches store and serve that dtype, including the pool-backed
  decode path that concatenates a gathered prefix with the new chunk;
- hooks the model module's ``scaled_dot_product_attention`` so the prefill
  path computes in the cache dtype too (an unpatched model would promote
  every cached token back to the model dtype on each call).
"""

from __future__ import annotations

import importlib.util
import unittest

from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=5, suite="extra-unit-test-mlx")

_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
_SKIP_REASON = "requires mlx + mlx_lm"

if _HAS_MLX:
    import mlx.core as mx
    from mlx_lm.models import qwen2

    from sglang.srt.hardware_backend.mlx.kv_cache import (
        ContiguousAttentionKVCache,
        MlxAttentionKVPool,
        MlxModelCacheLayout,
        PoolBackedAttentionKVCache,
        WindowedAttentionKVCache,
        find_attention_layers,
    )
    from sglang.srt.hardware_backend.mlx.model_runner import (
        MlxModelRunner,
        resolve_mlx_kv_cache_dtype,
    )
    from sglang.srt.hardware_backend.mlx.models import (
        install_vendored_model_architectures,
        minicpm5_moe_mlx,
    )
    from sglang.srt.hardware_backend.mlx.models.attention_dtype import (
        install_attention_compute_dtype,
    )


def _tiny_qwen2_model():
    args = qwen2.ModelArgs(
        model_type="qwen2",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=128,
        rope_theta=10000.0,
    )
    model = qwen2.Model(args)
    model.set_dtype(mx.float32)
    return model


def _runner_for(model, kv_dtype: mx.Dtype | None = None):
    layers, attrs = find_attention_layers(model)
    runner = MlxModelRunner.__new__(MlxModelRunner)
    runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(layers, attrs)
    runner._kv_cache_dtype = kv_dtype
    runner._mem_fraction_static = 0.5
    return runner


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestKVCacheDtypeResolution(CustomTestCase):
    def test_auto_keeps_inference(self):
        self.assertIsNone(resolve_mlx_kv_cache_dtype("auto"))

    def test_float_aliases(self):
        for name in ("bf16", "bfloat16"):
            self.assertEqual(resolve_mlx_kv_cache_dtype(name), mx.bfloat16)
        for name in ("fp16", "float16"):
            self.assertEqual(resolve_mlx_kv_cache_dtype(name), mx.float16)
        for name in ("fp32", "float32"):
            self.assertEqual(resolve_mlx_kv_cache_dtype(name), mx.float32)

    def test_quantized_dtypes_are_rejected(self):
        for name in ("fp8_e4m3", "fp8_e5m2", "int8", "nvfp4"):
            with self.assertRaises(ValueError) as ctx:
                resolve_mlx_kv_cache_dtype(name)
            self.assertIn("not supported by the MLX backend", str(ctx.exception))


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestAttnConfigOverride(CustomTestCase):
    def test_override_replaces_inferred_dtype(self):
        model = _tiny_qwen2_model()
        inferred = _runner_for(model)._get_attn_config()
        overridden = _runner_for(model, mx.bfloat16)._get_attn_config()
        self.assertEqual(inferred[2], mx.float32)
        self.assertEqual(overridden[2], mx.bfloat16)
        # Shape comes from the weights and must not change.
        self.assertEqual(inferred[:2], overridden[:2])

    def test_pool_size_doubles_for_half_width_dtype(self):
        model = _tiny_qwen2_model()
        fp32_tokens = _runner_for(model, mx.float32)._compute_pool_size(None)
        bf16_tokens = _runner_for(model, mx.bfloat16)._compute_pool_size(None)
        self.assertGreater(fp32_tokens, 0)
        self.assertAlmostEqual(bf16_tokens / fp32_tokens, 2.0, delta=0.05)

    def test_new_native_cache_uses_override(self):
        model = _tiny_qwen2_model()
        runner = _runner_for(model, mx.bfloat16)
        runner._max_seq_len = 16
        runner._pool = None
        cache = runner._new_native_cache()
        for layer_cache in cache:
            if isinstance(layer_cache, ContiguousAttentionKVCache):
                self.assertEqual(layer_cache.dtype, mx.bfloat16)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestCacheStorageDtype(CustomTestCase):
    def test_contiguous_stores_and_serves_override_dtype(self):
        cache = ContiguousAttentionKVCache(max_seq_len=8, dtype=mx.bfloat16)
        k = mx.random.normal((1, 2, 3, 4))
        v = mx.random.normal((1, 2, 3, 4))
        got_k, got_v = cache.update_and_fetch(k, v)
        self.assertEqual(got_k.dtype, mx.bfloat16)
        self.assertEqual(got_v.dtype, mx.bfloat16)
        mx.eval(got_k, got_v)
        self.assertLess(float(mx.max(mx.abs(got_k - k.astype(mx.bfloat16)))), 1e-6)

        cache.write_token(k[:, :, :1], v[:, :, :1])
        self.assertEqual(cache.keys.dtype, mx.bfloat16)
        self.assertEqual(cache.offset, 4)
        got_k, _ = cache.get_kv()
        self.assertEqual(got_k.shape[2], 4)
        self.assertEqual(got_k.dtype, mx.bfloat16)

    def test_contiguous_growth_keeps_override_dtype(self):
        cache = ContiguousAttentionKVCache(max_seq_len=2, dtype=mx.bfloat16)
        cache.update_and_fetch(
            mx.random.normal((1, 2, 2, 4)), mx.random.normal((1, 2, 2, 4))
        )
        got_k, _ = cache.update_and_fetch(
            mx.random.normal((1, 2, 2, 4)), mx.random.normal((1, 2, 2, 4))
        )
        mx.eval(got_k)
        self.assertEqual(got_k.dtype, mx.bfloat16)
        self.assertEqual(got_k.shape[2], 4)

    def test_windowed_stores_override_dtype(self):
        cache = WindowedAttentionKVCache(3, dtype=mx.bfloat16)
        k = mx.random.normal((1, 2, 2, 4))
        v = mx.random.normal((1, 2, 2, 4))
        cache.update_and_fetch(k, v)
        got_k, got_v = cache.get_kv()
        self.assertEqual((got_k.dtype, got_v.dtype), (mx.bfloat16, mx.bfloat16))
        cache.write_token(k[:, :, :1], v[:, :, :1])
        self.assertEqual(cache.keys.dtype, mx.bfloat16)

    def test_pool_backed_concat_stays_in_pool_dtype(self):
        pool = MlxAttentionKVPool(
            pool_size=8,
            num_layers=1,
            n_kv_heads=2,
            head_dim=4,
            dtype=mx.bfloat16,
        )
        slots = mx.arange(4, dtype=mx.int32)
        cache = PoolBackedAttentionKVCache(pool, 0, slots, prefix_len=2)
        # Prefix already resident in the pool (bf16), written in fp32.
        pool.set_kv(
            0,
            slots[:2],
            mx.random.normal((2, 2, 4)).astype(mx.float32),
            mx.random.normal((2, 2, 4)).astype(mx.float32),
        )
        k_new = mx.random.normal((1, 2, 2, 4))
        v_new = mx.random.normal((1, 2, 2, 4))
        got_k, got_v = cache.update_and_fetch(k_new, v_new)
        mx.eval(got_k, got_v)
        self.assertEqual((got_k.dtype, got_v.dtype), (mx.bfloat16, mx.bfloat16))
        self.assertEqual(got_k.shape[2], 4)
        self.assertEqual(pool.k_buffer[0].dtype, mx.bfloat16)

        contiguous = cache.to_contiguous(max_seq_len=8)
        self.assertEqual(contiguous.dtype, mx.bfloat16)
        # New chunk was cast once at write time, not per concat.
        self.assertEqual(cache._new_keys.dtype, mx.bfloat16)


@unittest.skipUnless(_HAS_MLX, _SKIP_REASON)
class TestAttentionComputeDtypeHook(CustomTestCase):
    def setUp(self):
        # The hook imports ``mlx_lm.models.<model_type>``; the vendored
        # architecture is registered under that name at load time.
        install_vendored_model_architectures("minicpm5_moe")
        self._original = minicpm5_moe_mlx.scaled_dot_product_attention
        self._had_marker = hasattr(
            minicpm5_moe_mlx, "_sglang_attention_compute_dtype"
        )
        self._marker = getattr(
            minicpm5_moe_mlx, "_sglang_attention_compute_dtype", None
        )

    def tearDown(self):
        minicpm5_moe_mlx.scaled_dot_product_attention = self._original
        if self._had_marker:
            minicpm5_moe_mlx._sglang_attention_compute_dtype = self._marker
        elif hasattr(minicpm5_moe_mlx, "_sglang_attention_compute_dtype"):
            del minicpm5_moe_mlx._sglang_attention_compute_dtype

    def test_hook_makes_attention_run_in_cache_dtype(self):
        q = mx.random.normal((1, 2, 3, 4))
        k = mx.random.normal((1, 2, 5, 4)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 5, 4)).astype(mx.bfloat16)
        expected = self._original(
            q.astype(mx.bfloat16), k, v, None, scale=0.5, mask="causal"
        )

        self.assertTrue(install_attention_compute_dtype("minicpm5_moe", mx.bfloat16))
        got = minicpm5_moe_mlx.scaled_dot_product_attention(
            q, k, v, None, scale=0.5, mask="causal"
        )
        mx.eval(got)
        self.assertEqual(got.dtype, mx.bfloat16)
        self.assertEqual(got.shape, expected.shape)
        self.assertLess(float(mx.max(mx.abs(got - expected))), 1e-3)

    def test_hook_is_noop_when_dtypes_match(self):
        q = mx.random.normal((1, 2, 3, 4)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 3, 4)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 3, 4)).astype(mx.bfloat16)
        expected = self._original(q, k, v, None, scale=0.5, mask="causal")
        install_attention_compute_dtype("minicpm5_moe", mx.bfloat16)
        got = minicpm5_moe_mlx.scaled_dot_product_attention(
            q, k, v, None, scale=0.5, mask="causal"
        )
        mx.eval(got)
        self.assertEqual(got.dtype, mx.bfloat16)
        self.assertTrue(bool(mx.all(got == expected)))

    def test_install_is_idempotent(self):
        self.assertTrue(install_attention_compute_dtype("minicpm5_moe", mx.bfloat16))
        patched = minicpm5_moe_mlx.scaled_dot_product_attention
        self.assertTrue(install_attention_compute_dtype("minicpm5_moe", mx.bfloat16))
        self.assertIs(minicpm5_moe_mlx.scaled_dot_product_attention, patched)


if __name__ == "__main__":
    unittest.main()
