"""Unlimited-OCR v2 packs its q/k/v and router projections into one GEMM."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.models.unlimited_ocr_v2 import UnlimitedOCRV2Attention
from sglang.srt.models.unlimited_ocr_v2_support.packed_projections import (
    pack_projections,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

HIDDEN, HEAD_DIM, HEADS, KV_HEADS, IDX_DIM = 256, 64, 4, 2, 128
# Q, K, V, router Q, router K, as in UnlimitedOCRV2Attention.
WIDTHS = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, IDX_DIM, IDX_DIM)
# Separate and packed GEMMs may accumulate in a different order.
_BF16_TOL = dict(rtol=1.6e-2, atol=1e-2)


def _projections(*, bias_on: int = -1) -> list:
    torch.manual_seed(20261223)
    layers = []
    for i, width in enumerate(WIDTHS):
        layer = ReplicatedLinear(
            HIDDEN, width, bias=i == bias_on, params_dtype=torch.bfloat16
        ).cuda()
        with torch.no_grad():
            layer.weight.copy_(torch.randn_like(layer.weight) / HIDDEN**0.5)
        layers.append(layer)
    return layers


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestUnlimitedOcrV2PackedProjections(CustomTestCase):
    @torch.inference_mode()
    def test_packed_gemm_matches_the_separate_projections(self):
        layers = _projections()
        x = torch.randn(37, HIDDEN, device="cuda", dtype=torch.bfloat16)
        expected = [layer(x)[0] for layer in layers]
        packed, sizes = pack_projections(layers)
        self.assertEqual(sizes, WIDTHS)
        for got, want in zip(F.linear(x, packed).split(sizes, -1), expected):
            torch.testing.assert_close(got, want, **_BF16_TOL)

    @torch.inference_mode()
    def test_weights_become_views_of_the_packed_matrix(self):
        layers = _projections()
        before = [layer.weight.clone() for layer in layers]
        packed, _ = pack_projections(layers)
        start = packed.data_ptr()
        end = start + packed.numel() * packed.element_size()
        for layer, want in zip(layers, before):
            self.assertTrue(start <= layer.weight.data_ptr() < end)
            self.assertTrue(torch.equal(layer.weight, want))
        # A weight update through one projection lands in the packed matrix.
        layers[1].weight.fill_(0.5)
        rows = slice(WIDTHS[0], WIDTHS[0] + WIDTHS[1])
        self.assertTrue(bool((packed[rows] == 0.5).all()))

    @torch.inference_mode()
    def test_a_weight_reload_keeps_the_packed_address(self):
        names = ("q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj")
        layers = _projections()
        attention = SimpleNamespace(qkv_index_weight=None, **dict(zip(names, layers)))
        UnlimitedOCRV2Attention.fuse_projections(attention)
        packed = attention.qkv_index_weight
        # load_weights copies in place, then calls fuse_projections again.
        for layer in layers:
            layer.weight.copy_(layer.weight * 0.5)
        want = torch.cat([layer.weight for layer in layers])
        UnlimitedOCRV2Attention.fuse_projections(attention)
        # Captured decode graphs hold this address.
        self.assertIs(attention.qkv_index_weight, packed)
        self.assertTrue(torch.equal(packed, want))
        for layer, view in zip(layers, packed.split(WIDTHS)):
            self.assertEqual(layer.weight.data_ptr(), view.data_ptr())

    def test_a_projection_with_bias_leaves_all_weights_alone(self):
        layers = _projections(bias_on=2)
        pointers = [layer.weight.data_ptr() for layer in layers]
        self.assertIsNone(pack_projections(layers))
        self.assertEqual([layer.weight.data_ptr() for layer in layers], pointers)

    @torch.inference_mode()
    def test_router_norm_reads_a_column_slice_like_a_dense_tensor(self):
        norm = GemmaRMSNorm(IDX_DIM, eps=1e-6).cuda().to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight) / 10)
        packed = torch.randn(37, 3 * IDX_DIM, device="cuda", dtype=torch.bfloat16)
        column = packed[:, IDX_DIM : 2 * IDX_DIM]
        self.assertFalse(column.is_contiguous())
        self.assertTrue(torch.equal(norm(column), norm(column.contiguous())))


if __name__ == "__main__":
    unittest.main()
