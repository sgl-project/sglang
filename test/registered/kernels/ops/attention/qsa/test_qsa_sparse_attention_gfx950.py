"""gfx950 Gluon QSA sparse attention against the in-tree sparse GQA reference.

``QwenSparseAttnBackend`` routes QSA prefill and decode to the ported gfx950 Gluon kernel in
``kernels/ops/attention/qsa_sparse_attention_gluon_gfx950.py`` under ``SGLANG_ROCM_GFX950_QSA_ATTN``.
"""

import unittest

import torch

from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.environ import envs
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend
from sglang.srt.layers.attention.qsa.kernel import qsa_sparse_attention_reference
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()
# Qwen3.8-Flash-Next full-attention layer: 24 query heads over 2 KV heads, d=256, and
# 512 compressed blocks x ratio 4 + 3 selected tokens per row.
_HEADS, _KV_HEADS, _DIM, _WIDTH = 24, 2, 256, 2051
_NUM_SLOTS, _CONTEXT = 16384, 8192


def _inputs(rows: int, kv_dtype: torch.dtype, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, _HEADS, _DIM, generator=gen, device="cuda")
    k = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    v = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    # Slot 0 is the KV pool's padding slot, so no token maps to it.
    table = torch.randint(
        1, _NUM_SLOTS, (3, _CONTEXT), generator=gen, device="cuda", dtype=torch.int32
    )
    table_rows = torch.arange(rows, device="cuda") % 3
    positions = torch.randint(
        0, _CONTEXT, (rows, _WIDTH), generator=gen, device="cuda", dtype=torch.int32
    )
    # Holes between valid positions, and positions past the end of short rows.
    positions[1::2, ::3] = -1
    lengths = torch.randint(
        1, _CONTEXT + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32
    )
    lengths[0], lengths[1] = 0, _CONTEXT
    return (
        q.to(torch.bfloat16),
        k.to(kv_dtype),
        v.to(kv_dtype),
        (positions, table, table_rows, lengths),
    )


def _slots(positions, table, table_rows, lengths):
    valid = (positions >= 0) & (positions < lengths[:, None])
    slots = table[table_rows[:, None], positions.clamp(min=0).long()]
    return torch.where(valid, slots, -1)


def _launch(q, k, v, selection, max_seqlen_q):
    from sglang.kernels.ops.attention.qsa_sparse_attention_gluon_gfx950 import (
        launch_gluon_qsa_sparse_attention_gfx950,
    )

    return launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k,
        v,
        *selection,
        scale=_DIM**-0.5,
        max_seqlen_q=max_seqlen_q,
        metadata_capacity_rows=None,
        k_scale=1.0,
        v_scale=1.0,
    )


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestQSASparseAttentionGfx950(CustomTestCase):
    def _assert_matches_reference(self, rows, kv_dtype, max_seqlen_q, seed):
        q, k, v, selection = _inputs(rows, kv_dtype, seed)
        out = _launch(q, k, v, selection, max_seqlen_q)
        ref = qsa_sparse_attention_reference(q, k, v, _slots(*selection), _DIM**-0.5)
        self.assertEqual(out.shape, ref.shape)
        self.assertTrue(torch.all(out[0] == 0), "a row with no selection must be 0")
        error = (out.float() - ref.float()).abs().max() / ref.float().abs().max()
        self.assertLess(error.item(), 1e-2)

    def test_decode_rows_with_bf16_kv_match_reference(self):
        self._assert_matches_reference(
            rows=8, kv_dtype=torch.bfloat16, max_seqlen_q=1, seed=0
        )

    def test_prefill_rows_with_fp8_kv_match_reference(self):
        self._assert_matches_reference(
            rows=96, kv_dtype=torch.float8_e4m3fn, max_seqlen_q=0, seed=1
        )

    def test_batch_invariant_mode_keeps_a_row_bit_identical_in_any_batch(self):
        # Otherwise a small batch splits each row over more workgroups.
        q, k, v, selection = _inputs(rows=1024, kv_dtype=torch.bfloat16, seed=2)
        positions, table, table_rows, lengths = selection
        first = (positions[:8], table, table_rows[:8], lengths[:8])
        with set_batch_invariant_mode():
            large = _launch(q, k, v, selection, max_seqlen_q=1)
            small = _launch(q[:8], k, v, first, max_seqlen_q=1)
        self.assertTrue(torch.equal(small, large[:8]))


class TestQSASparseAttentionGfx950Switch(CustomTestCase):
    def tearDown(self):
        qsa_backend._resolve_gfx950_sparse_attention.cache_clear()

    def test_switch_off_keeps_the_existing_kernels(self):
        qsa_backend._resolve_gfx950_sparse_attention.cache_clear()
        with envs.SGLANG_ROCM_GFX950_QSA_ATTN.override(False):
            self.assertIsNone(qsa_backend._resolve_gfx950_sparse_attention())

    @unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
    def test_switch_on_selects_the_gfx950_kernel(self):
        from sglang.kernels.ops.attention.qsa_sparse_attention_gluon_gfx950 import (
            launch_gluon_qsa_sparse_attention_gfx950,
        )

        qsa_backend._resolve_gfx950_sparse_attention.cache_clear()
        with envs.SGLANG_ROCM_GFX950_QSA_ATTN.override(True):
            self.assertIs(
                qsa_backend._resolve_gfx950_sparse_attention(),
                launch_gluon_qsa_sparse_attention_gfx950,
            )


if __name__ == "__main__":
    unittest.main()
