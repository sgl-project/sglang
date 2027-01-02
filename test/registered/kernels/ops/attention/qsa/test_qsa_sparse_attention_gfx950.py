"""The gfx950 Gluon QSA decode kernel matches the reference, and batch-invariant mode
gives a row the same bits in any batch. The backend sends it only operands it supports."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.environ import envs
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend
from sglang.srt.layers.attention.qsa.kernel import qsa_sparse_attention_reference
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()
# Qwen3.8-Flash-Next full-attention layer: 24 query heads over 2 KV heads, d=256, and
# 512 compressed blocks x ratio 4 + 3 selected tokens per row.
_HEADS, _KV_HEADS, _DIM, _WIDTH = 24, 2, 256, 2051
_NUM_SLOTS, _CONTEXT = 16384, 8192


def _inputs(rows: int, seed: int, kv_dtype=torch.float8_e4m3fn):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, _HEADS, _DIM, generator=gen, device="cuda")
    k = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    v = torch.randn(_NUM_SLOTS, _KV_HEADS, _DIM, generator=gen, device="cuda")
    # Slot 0 is the KV pool's padding. Slot 1 holds token 0, which no row selects.
    k[:2] = v[:2] = float("nan")
    table = torch.randint(
        2, _NUM_SLOTS, (4, _CONTEXT), generator=gen, device="cuda", dtype=torch.int32
    )
    table[:, 0] = 1
    table_rows = 1 + torch.arange(rows, device="cuda") % 3
    positions = torch.randint(
        1, _CONTEXT, (rows, _WIDTH), generator=gen, device="cuda", dtype=torch.int32
    )
    # Holes after the first position, and positions past the end of short rows.
    positions = positions.sort(dim=1).values
    positions[1::2, 1::3] = -1
    lengths = torch.randint(
        1, _CONTEXT + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32
    )
    lengths[0], lengths[1] = 0, _CONTEXT
    # Row 0 has no tokens, so its slot table was never written.
    table[0] = table_rows[0] = 0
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


def _launch(q, k, v, selection):
    from sglang.kernels.ops.attention.qsa_sparse_attention_gluon_gfx950 import (
        launch_gluon_qsa_sparse_attention_gfx950,
    )

    return launch_gluon_qsa_sparse_attention_gfx950(
        q, k, v, *selection, scale=_DIM**-0.5
    )


def _backend_decode(q, k, v, selection, enabled):
    positions, table, table_rows, lengths = selection
    backend = qsa_backend.QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(
        SimpleNamespace(get_key_buffer=lambda _: k, get_value_buffer=lambda _: v)
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=table)
    backend.forward_metadata = SimpleNamespace(
        is_cuda_graph=False, sequence_lengths=lengths, row_req_pool_indices=table_rows
    )
    layer = SimpleNamespace(layer_id=0, scaling=_DIM**-0.5)
    qsa_backend._resolve_gfx950_sparse_attention.cache_clear()
    try:
        with envs.SGLANG_ROCM_GFX950_QSA_ATTN.override(enabled):
            out = backend._forward_paged_attention(q, layer, None, positions)
    finally:
        qsa_backend._resolve_gfx950_sparse_attention.cache_clear()
    return out.reshape(q.shape)


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestQSASparseAttentionGfx950(CustomTestCase):
    def test_decode_rows_match_reference(self):
        # 8 rows split over four-wave workgroups, 96 rows over two-wave ones. 128
        # rows need no split and no merge launch.
        for rows, kv_dtype in itertools.product(
            (8, 96, 128), (torch.float8_e4m3fn, torch.bfloat16)
        ):
            with self.subTest(rows=rows, kv_dtype=kv_dtype):
                q, k, v, selection = _inputs(rows, seed=0, kv_dtype=kv_dtype)
                if kv_dtype == torch.bfloat16:
                    v *= 1e7  # Averages of these values exceed the FP16 range.
                out = _launch(q, k, v, selection)
                slots = _slots(*selection)
                ref = qsa_sparse_attention_reference(q, k, v, slots, _DIM**-0.5)
                self.assertEqual(out.shape, ref.shape)
                self.assertTrue(torch.all(out[0] == 0), "an empty row must be 0")
                error = (out.float() - ref.float()).abs().max()
                self.assertLess((error / ref.float().abs().max()).item(), 1e-2)

    def test_batch_invariant_mode_keeps_a_row_bit_identical_in_any_batch(self):
        # Otherwise a small batch splits each row over more workgroups.
        q, k, v, selection = _inputs(rows=1024, seed=2)
        positions, table, table_rows, lengths = selection
        first = (positions[:8], table, table_rows[:8], lengths[:8])
        with set_batch_invariant_mode():
            large = _launch(q, k, v, selection)
            small = _launch(q[:8], k, v, first)
        self.assertTrue(torch.equal(small, large[:8]))

    def test_backend_serves_bf16_and_fp32_queries(self):
        # The kernel takes BF16 queries only. FP32 queries need the fallback.
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            q, k, v, selection = _inputs(rows=8, seed=0, kv_dtype=kv_dtype)
            slots = _slots(*selection)
            ref = qsa_sparse_attention_reference(q, k, v, slots, _DIM**-0.5)
            for dtype, enabled in itertools.product(
                (torch.bfloat16, torch.float32), (True, False)
            ):
                with self.subTest(kv_dtype=kv_dtype, dtype=dtype, enabled=enabled):
                    out = _backend_decode(q.to(dtype), k, v, selection, enabled)
                    error = (out.float() - ref.float()).abs().max()
                    self.assertLess((error / ref.float().abs().max()).item(), 1e-2)
                    if dtype == torch.bfloat16 and enabled:
                        self.assertTrue(torch.equal(out, _launch(q, k, v, selection)))

    def test_backend_rejects_page_major_caches(self):
        q, k, v, (positions, table, table_rows, lengths) = _inputs(rows=8, seed=0)
        # Read as token-major, slot 64 would come from page 64, not from page 1.
        # Slots below the page count keep such a read inside the cache.
        selection = (positions, table % (_NUM_SLOTS // 64), table_rows, lengths)
        # [pages, heads, page, dim] and [pages, heads, dim / 16, page, 16].
        k_hnd, v_hnd = (x.unflatten(0, (-1, 64)).transpose(1, 2) for x in (k, v))
        k_5d, v_5d = (x.unflatten(-1, (-1, 16)).transpose(2, 3) for x in (k_hnd, v_hnd))
        for keys, values in ((k_hnd, v_hnd), (k_5d, v_5d)):
            keys, values = keys.contiguous(), values.contiguous()
            for enabled in (True, False):
                with self.subTest(ndim=keys.dim(), enabled=enabled):
                    with self.assertRaises(NotImplementedError):
                        _backend_decode(q, keys, values, selection, enabled)


if __name__ == "__main__":
    unittest.main()
