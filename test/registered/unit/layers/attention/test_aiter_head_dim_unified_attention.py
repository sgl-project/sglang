"""AITER decode routing for head dims that paged_attention_ragged cannot cover."""

import unittest
from types import SimpleNamespace

from sglang.srt.layers.attention.aiter_backend import (
    _PAGED_RAGGED_HEAD_DIM_MULTIPLE,
    AiterAttnBackend,
    _paged_ragged_covers_head_dim,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# head_dim -> whether aiter's paged_attention_ragged decode covers it.
_COVERED = {64: True, 80: False, 96: False, 128: True, 192: True, 256: True}


def _backend(head_dim, v_head_dim=None, use_mla=False, vec5d=False, unified=False):
    """A minimal stub carrying only the attributes the head-dim routing reads."""
    backend = SimpleNamespace(
        use_mla=use_mla,
        head_dim=head_dim,
        v_head_dim=head_dim if v_head_dim is None else v_head_dim,
        kv_cache_is_vectorized_5d=vec5d,
        use_triton_unified_attention=unified,
    )
    AiterAttnBackend._force_unified_attention_for_head_dim(backend)
    return backend


class TestPagedRaggedHeadDimCoverage(CustomTestCase):
    def test_multiple(self):
        self.assertEqual(_PAGED_RAGGED_HEAD_DIM_MULTIPLE, 64)
        for head_dim, covered in _COVERED.items():
            self.assertEqual(
                _paged_ragged_covers_head_dim(head_dim, head_dim), covered, head_dim
            )

    def test_value_head_dim_alone_breaks_it(self):
        # qk_head_dim 128 with a 96-wide value head still loses value dims 64..95.
        self.assertFalse(_paged_ragged_covers_head_dim(128, 96))
        self.assertFalse(_paged_ragged_covers_head_dim(96, 128))


class TestHeadDimUnifiedAttention(CustomTestCase):
    def test_odd_head_dims_force_unified_attention(self):
        for head_dim in (80, 96):
            backend = _backend(head_dim)
            self.assertTrue(backend.head_dim_forces_unified_attention, head_dim)
            self.assertTrue(backend.use_triton_unified_attention, head_dim)

    def test_odd_value_head_dim_forces_unified_attention(self):
        backend = _backend(128, v_head_dim=96)
        self.assertTrue(backend.head_dim_forces_unified_attention)
        self.assertTrue(backend.use_triton_unified_attention)

    def test_aligned_head_dims_keep_paged_ragged_decode(self):
        for head_dim in (64, 128, 192, 256):
            backend = _backend(head_dim)
            self.assertFalse(backend.head_dim_forces_unified_attention, head_dim)
            self.assertFalse(backend.use_triton_unified_attention, head_dim)

    def test_mla_keeps_its_own_decode(self):
        for head_dim in (64, 128, 576):
            backend = _backend(head_dim, use_mla=True)
            self.assertFalse(backend.head_dim_forces_unified_attention, head_dim)
            self.assertFalse(backend.use_triton_unified_attention, head_dim)

    def test_vectorized_5d_pool_keeps_its_gluon_decode(self):
        # That pool reaches neither paged_attention_ragged nor unified_attention.
        backend = _backend(96, vec5d=True)
        self.assertFalse(backend.head_dim_forces_unified_attention)
        self.assertFalse(backend.use_triton_unified_attention)

    def test_env_selected_unified_attention_stays_on(self):
        backend = _backend(96, unified=True)
        self.assertTrue(backend.head_dim_forces_unified_attention)
        self.assertTrue(backend.use_triton_unified_attention)


if __name__ == "__main__":
    unittest.main()
