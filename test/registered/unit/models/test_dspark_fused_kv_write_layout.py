"""Unit tests for the DSpark fused draft KV write's pool decision (BF16 or FP8
pool, or the per-layer write) -- no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.environ import envs
from sglang.srt.models import dspark
from sglang.srt.models.dspark import (
    DSparkDraftMixin,
    _fused_fp8_layer_scales,
    _fused_kv_pool_is_fp8,
)
from sglang.test.test_utils import CustomTestCase

LAYERS, HEADS, HEAD_DIM, POOL = 3, 2, 64, 8
KV = HEADS * HEAD_DIM


class RotaryEmbedding:
    """Named like the plain RoPE the fused write accepts."""

    position_start = 0
    rotary_dim = HEAD_DIM
    is_neox_style = True
    cos_sin_cache = torch.zeros(4, HEAD_DIM)


def _draft(pool_dtype, *, k_scale=None, v_scale=None, store_dtype=None):
    rotary = RotaryEmbedding()
    buf_dtype = store_dtype or pool_dtype
    bufs = {
        i: (
            torch.zeros(POOL, HEADS, HEAD_DIM, dtype=buf_dtype),
            torch.zeros(POOL, HEADS, HEAD_DIM, dtype=buf_dtype),
        )
        for i in range(LAYERS)
    }
    pool = SimpleNamespace(
        dtype=pool_dtype,
        layer_router=SimpleNamespace(
            layer=lambda layer_id: SimpleNamespace(owner=True),
            read=lambda layer_id: SimpleNamespace(
                key=lambda: bufs[layer_id][0], value=lambda: bufs[layer_id][1]
            ),
        ),
    )

    def scale_float(scale):
        if isinstance(scale, torch.Tensor) and scale.ndim == 0:
            return float(scale)
        return None

    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                head_dim=HEAD_DIM,
                kv_size=KV,
                rotary_emb=rotary,
                k_norm=SimpleNamespace(
                    weight=SimpleNamespace(data=torch.ones(HEAD_DIM)),
                    variance_epsilon=1e-6,
                ),
                attn=SimpleNamespace(
                    layer_id=i,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    k_scale_float=scale_float(k_scale),
                    v_scale_float=scale_float(v_scale),
                ),
            )
        )
        for i in range(LAYERS)
    ]
    draft = SimpleNamespace(
        layers=layers,
        _fused_kv_write_refusal=None,
        _fused_k_norm_weights=lambda: [
            layer.self_attn.k_norm.weight.data for layer in layers
        ],
    )
    return draft, pool


def _layout(draft, pool):
    return DSparkDraftMixin._fused_kv_write_layout(draft, pool, project=lambda x: x)


class TestFusedKvPoolIsFp8(CustomTestCase):
    def test_pool_kinds(self):
        bf16 = torch.zeros(1, dtype=torch.bfloat16)
        fp8 = torch.zeros(1, dtype=fp8_dtype)
        raw = torch.zeros(1, dtype=torch.uint8)
        fp8_pool = SimpleNamespace(dtype=fp8_dtype)
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, bf16, bf16), False)
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, fp8, fp8), True)
        # An FP8 pool stored as bytes.
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, raw, raw), True)
        # Bytes of some other pool dtype, and mixed K/V dtypes, are not handled.
        other = SimpleNamespace(dtype=torch.float16)
        self.assertIsNone(_fused_kv_pool_is_fp8(other, raw, raw))
        self.assertIsNone(_fused_kv_pool_is_fp8(fp8_pool, fp8, bf16))


class TestFusedFp8LayerScales(CustomTestCase):
    def _attn(self, k_scale, v_scale, k_float=None, v_float=None):
        return SimpleNamespace(
            k_scale=k_scale,
            v_scale=v_scale,
            k_scale_float=k_float,
            v_scale_float=v_float,
        )

    def test_no_scale_is_one(self):
        self.assertEqual(
            _fused_fp8_layer_scales(self._attn(None, None)), (1.0, False, 1.0, False)
        )

    def test_host_numbers_and_cpu_scalars(self):
        self.assertEqual(
            _fused_fp8_layer_scales(self._attn(0.5, torch.tensor(2.0))),
            (0.5, False, 2.0, False),
        )

    def test_unresolvable_scale(self):
        per_head = torch.ones(HEADS)
        self.assertIsNone(_fused_fp8_layer_scales(self._attn(per_head, None)))


class TestFusedKvWriteLayout(CustomTestCase):
    def test_bf16_pool_needs_no_switch(self):
        draft, pool = _draft(torch.bfloat16)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(False):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        self.assertIsNone(bundle.fp8_scales)
        self.assertIsNone(bundle.fp8_pool)

    def test_fp8_pool_is_refused_with_the_switch_off(self):
        draft, pool = _draft(fp8_dtype)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(False):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("SGLANG_DSPARK_FUSED_KV_WRITE_FP8", draft._fused_kv_write_refusal)

    def test_fp8_pool_with_the_switch_on(self):
        draft, pool = _draft(fp8_dtype, k_scale=0.5, v_scale=torch.tensor(2.0))
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.fp8_scales.dtype, torch.float32)
        self.assertEqual(bundle.fp8_scales.tolist(), [[0.5, 2.0]] * LAYERS)
        self.assertEqual(bundle.fp8_pool.dtype, fp8_dtype)
        self.assertFalse(bundle.k_scale_is_tensor)
        self.assertFalse(bundle.v_scale_is_tensor)

    def test_fp8_pool_stored_as_bytes(self):
        draft, pool = _draft(fp8_dtype, store_dtype=torch.uint8)
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        # No layer scale: the kernel stores x itself.
        self.assertEqual(bundle.fp8_scales.tolist(), [[1.0, 1.0]] * LAYERS)
        self.assertEqual(bundle.fp8_pool.dtype, fp8_dtype)

    def test_fp8_pool_without_the_fused_fp8_store(self):
        draft, pool = _draft(fp8_dtype)
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=False
            ),
        ):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("fused FP8 store", draft._fused_kv_write_refusal)

    def test_unresolvable_scale_is_refused(self):
        draft, pool = _draft(fp8_dtype, k_scale=torch.ones(HEADS))
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("scale", draft._fused_kv_write_refusal)

    def test_other_pool_dtype_is_refused(self):
        draft, pool = _draft(torch.float16)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("float16", draft._fused_kv_write_refusal)


if __name__ == "__main__":
    unittest.main()
