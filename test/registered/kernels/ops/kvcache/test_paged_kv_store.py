"""Paged K/V rows: the store kernel and the attention kernels agree on where
token ``t`` of a layer-major page lives."""

import unittest

import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.kvcache.paged_kv_store import store_kv_rows_paged
from sglang.srt.mem_cache.kv.layout.composite import (
    CompositeSubPoolSpec,
    LayerMajorKVRows,
)
from sglang.srt.mem_cache.kv.layout.mha import _head_rows
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_PAGE, _LAYERS, _PAGES = 16, 3, 40
_Q_HEADS, _KV_HEADS, _DIM, _V_DIM = 16, 4, 64, 32
_SPLITS = 8


def _layer_major_buffers(device):
    k_row = _KV_HEADS * _DIM * 2
    v_row = _KV_HEADS * _V_DIM * 2
    part = LayerMajorKVRows(
        name="kv", layer_num=_LAYERS, k_row_bytes=k_row, v_row_bytes=v_row
    )
    spec = CompositeSubPoolSpec(
        name="full",
        layer_num=_LAYERS,
        grow_direction="down",
        page_size=_PAGE,
        parts=(part,),
    )
    raw = torch.zeros(_PAGES * spec.page_bytes(), dtype=torch.uint8, device=device)
    k = [
        _head_rows(rows, head_num=_KV_HEADS, head_dim=_DIM, dtype=torch.bfloat16)
        for rows in part.views(raw, offset=0, spec=spec, pages=_PAGES)
    ]
    v = [
        _head_rows(rows, head_num=_KV_HEADS, head_dim=_V_DIM, dtype=torch.bfloat16)
        for rows in part.value_views(raw, offset=0, spec=spec, pages=_PAGES)
    ]
    return raw, k, v


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestPagedKVRows(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda"
        self.n = 300
        self.raw, self.k_buffer, self.v_buffer = _layer_major_buffers(self.device)
        # Scattered ids past the sink page, so no order of pages or rows helps.
        ids = _PAGE + torch.randperm(_PAGES * _PAGE - _PAGE, device=self.device)
        self.loc = ids[: self.n].to(torch.int64)
        self.k = [
            torch.randn(
                self.n, _KV_HEADS, _DIM, device=self.device, dtype=torch.bfloat16
            )
            for _ in range(_LAYERS)
        ]
        self.v = [
            torch.randn(
                self.n, _KV_HEADS, _V_DIM, device=self.device, dtype=torch.bfloat16
            )
            for _ in range(_LAYERS)
        ]
        for layer in range(_LAYERS):
            store_kv_rows_paged(
                k=self.k[layer],
                v=self.v[layer],
                k_buffer=self.k_buffer[layer],
                v_buffer=self.v_buffer[layer],
                loc=self.loc,
            )

    def test_store_writes_each_row_once(self):
        page, tok = self.loc // _PAGE, self.loc % _PAGE
        for layer in range(_LAYERS):
            self.assertTrue(torch.equal(self.k_buffer[layer][page, tok], self.k[layer]))
            self.assertTrue(torch.equal(self.v_buffer[layer][page, tok], self.v[layer]))
        untouched = torch.ones(_PAGES * _PAGE, dtype=torch.bool, device=self.device)
        untouched[self.loc] = False
        rest = untouched.view(_PAGES, _PAGE)
        for layer in range(_LAYERS):
            self.assertFalse(bool(self.k_buffer[layer][rest].any()))
            self.assertFalse(bool(self.v_buffer[layer][rest].any()))

    def _decode(self, q, k, v, kv_indices, page_size):
        heads = q.shape[1]
        out = torch.empty(1, heads, _V_DIM, dtype=torch.bfloat16, device=self.device)
        logits = torch.empty(
            1, heads, _SPLITS, _V_DIM, dtype=torch.float32, device=self.device
        )
        lse = torch.empty(1, heads, _SPLITS, dtype=torch.float32, device=self.device)
        decode_attention_fwd(
            q,
            k,
            v,
            out,
            torch.tensor([0, self.n], dtype=torch.int32, device=self.device),
            kv_indices,
            logits,
            lse,
            torch.full((1,), _SPLITS, dtype=torch.int32, device=self.device),
            _SPLITS,
            _DIM**-0.5,
            1.0,
            1.0,
            page_size=page_size,
        )
        return out

    def test_decode_attention_reads_the_stored_rows(self):
        """Decode attention over the paged views at the stored ids equals
        attention over the same rows packed in order, with grouped query heads
        and with one query head per KV head."""
        packed_ids = torch.arange(self.n, dtype=torch.int64, device=self.device)
        for heads in (_Q_HEADS, _KV_HEADS):
            q = torch.randn(1, heads, _DIM, dtype=torch.bfloat16, device=self.device)
            for layer in range(_LAYERS):
                expected = self._decode(q, self.k[layer], self.v[layer], packed_ids, 1)
                got = self._decode(
                    q, self.k_buffer[layer], self.v_buffer[layer], self.loc, _PAGE
                )
                self.assertTrue(torch.equal(expected, got))


if __name__ == "__main__":
    unittest.main()
