"""The gfx950 Gluon QSA decode kernel matches the reference, and batch-invariant mode
gives a row the same bits in any batch."""

import unittest

import torch

from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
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


def _inputs(rows: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, _HEADS, _DIM, generator=gen, device="cuda")
    k = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    v = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    # No token maps to slots 0 (the KV pool's padding) and 1, so they can hold anything.
    k[:2] = v[:2] = float("nan")
    table = torch.randint(
        2, _NUM_SLOTS, (4, _CONTEXT), generator=gen, device="cuda", dtype=torch.int32
    )
    table_rows = 1 + torch.arange(rows, device="cuda") % 3
    positions = torch.randint(
        0, _CONTEXT, (rows, _WIDTH), generator=gen, device="cuda", dtype=torch.int32
    )
    # Holes between valid positions, and positions past the end of short rows.
    positions[1::2, ::3] = -1
    lengths = torch.randint(
        1, _CONTEXT + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32
    )
    lengths[0], lengths[1] = 0, _CONTEXT
    # Row 0 has no tokens, so its slot table was never written.
    table[0] = table_rows[0] = 0
    return (
        q.to(torch.bfloat16),
        k.to(torch.float8_e4m3fn),
        v.to(torch.float8_e4m3fn),
        (positions, table, table_rows, lengths),
    )


def _slots(positions, table, table_rows, lengths):
    valid = (positions >= 0) & (positions < lengths[:, None])
    slots = table[table_rows[:, None], positions.clamp(min=0).long()]
    return torch.where(valid, slots, -1)


def _launch(q, k, v, selection):
    from sglang.kernels.ops.attention.qsa_sparse_attention_gluon_gfx950 import (
        launch_gluon_qsa_sparse_attention_gfx950,
    )

    return launch_gluon_qsa_sparse_attention_gfx950(
        q, k, v, *selection, scale=_DIM**-0.5
    )


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestQSASparseAttentionGfx950(CustomTestCase):
    def test_decode_rows_match_reference(self):
        q, k, v, selection = _inputs(rows=8, seed=0)
        out = _launch(q, k, v, selection)
        ref = qsa_sparse_attention_reference(q, k, v, _slots(*selection), _DIM**-0.5)
        self.assertEqual(out.shape, ref.shape)
        self.assertTrue(torch.all(out[0] == 0), "a row with no selection must be 0")
        error = (out.float() - ref.float()).abs().max() / ref.float().abs().max()
        self.assertLess(error.item(), 1e-2)

    def test_batch_invariant_mode_keeps_a_row_bit_identical_in_any_batch(self):
        # Otherwise a small batch splits each row over more workgroups.
        q, k, v, selection = _inputs(rows=1024, seed=2)
        positions, table, table_rows, lengths = selection
        first = (positions[:8], table, table_rows[:8], lengths[:8])
        with set_batch_invariant_mode():
            large = _launch(q, k, v, selection)
            small = _launch(q[:8], k, v, first)
        self.assertTrue(torch.equal(small, large[:8]))


if __name__ == "__main__":
    unittest.main()
