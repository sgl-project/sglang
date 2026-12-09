"""Kimi-K3.1 merged MLA front (--enable-amd-monokernel on gfx950): weight layout,
the gate, and the precomputed Stage-1 hand-off."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.models.kimi_k3 as kimi_k3
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.kimi_k3 import KimiK3MLAAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN, N_QKV, N_G, N_K, N_W = 64, 48, 32, 16, 8


class _Linear(torch.nn.Module):
    def __init__(self, rows: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(
            torch.randn(rows, HIDDEN, generator=gen).bfloat16(), requires_grad=False
        )
        self.quant_method = UnquantizedLinearMethod()


class _Prologue:
    k_gate_weight = None

    @staticmethod
    def applies(*_):
        return True


def _attention(use_output_gate: bool = True) -> KimiK3MLAAttention:
    attn = KimiK3MLAAttention.__new__(KimiK3MLAAttention)
    torch.nn.Module.__init__(attn)
    attn.layer_id = 0
    attn.use_output_gate = use_output_gate
    attn.use_dsa = True
    attn.has_fused_proj = True
    attn._merged_stage1_w = None
    attn._merged_stage1_dims = None
    attn._merged_stage1_gate = None
    attn.fused_qkv_a_proj_with_mqa = _Linear(N_QKV, 0)
    attn.g_proj = _Linear(N_G, 1)
    attn.indexer = torch.nn.Module()
    attn.indexer.wk = _Linear(N_K, 2)
    attn.indexer.weights_proj = _Linear(N_W, 3)
    attn.indexer.skip_rope = True
    attn.indexer.bf16_head_gate = True
    attn.indexer.rocm_nope_prologue = _Prologue()
    attn.indexer.ssmax_scaling_s = None
    return attn


def _linears(attn):
    return (
        attn.fused_qkv_a_proj_with_mqa,
        attn.g_proj,
        attn.indexer.wk,
        attn.indexer.weights_proj,
    )


def _prepare(attn, monokernel: bool):
    with (
        patch.object(kimi_k3, "_is_gfx95", True),
        published_topology(enable_amd_monokernel=monokernel),
    ):
        attn.prepare_merged_stage1_weights()


class TestKimiK3MergedMLAFront(CustomTestCase):
    def test_weights_stay_separate_without_the_monokernel(self):
        """The merged GEMM is not bitwise the separate GEMMs, so it is opt-in."""
        attn = _attention()
        before = [linear.weight.data_ptr() for linear in _linears(attn)]
        _prepare(attn, monokernel=False)
        self.assertIsNone(attn._merged_stage1_w)
        self.assertEqual(
            [linear.weight.data_ptr() for linear in _linears(attn)], before
        )

    def test_each_weight_becomes_a_row_slice_of_one_buffer(self):
        """The four weights keep their values and alias the merged buffer at the
        offsets prepare_qkv_latent splits the GEMM output at."""
        attn = _attention()
        before = [linear.weight.data.clone() for linear in _linears(attn)]
        _prepare(attn, monokernel=True)
        merged = attn._merged_stage1_w
        self.assertEqual(attn._merged_stage1_dims, (N_QKV, N_G, N_K, N_W))
        self.assertEqual(tuple(merged.shape), (N_QKV + N_G + N_K + N_W, HIDDEN))
        start = 0
        for linear, weight in zip(_linears(attn), before):
            self.assertTrue(torch.equal(linear.weight.data, weight))
            self.assertEqual(
                linear.weight.data.data_ptr(), merged[start].data_ptr(), "not a view"
            )
            start += weight.shape[0]
        k_gate = attn.indexer.rocm_nope_prologue.k_gate_weight
        self.assertEqual(k_gate.data_ptr(), merged[N_QKV + N_G].data_ptr())
        self.assertEqual(k_gate.shape[0], N_K + N_W)

    def test_precomputed_stage1_is_split_at_the_merged_offsets(self):
        """A plugin's Stage-1 output hands q/kv latent, the gate and, only where the
        indexer would take them, wk / weights_proj."""
        attn = _attention()
        _prepare(attn, monokernel=True)
        stage1 = torch.arange(3 * (N_QKV + N_G + N_K + N_W)).view(3, -1).bfloat16()
        hidden = torch.zeros(3, HIDDEN, dtype=torch.bfloat16)
        for indexer_takes_kw in (True, False):
            with self.subTest(indexer_takes_kw=indexer_takes_kw):
                attn.__dict__["_precomputed_stage1"] = stage1
                with patch.object(
                    KimiK3MLAAttention, "_merge_all_four", return_value=indexer_takes_kw
                ):
                    latent = attn.prepare_qkv_latent(hidden, SimpleNamespace())
                self.assertTrue(torch.equal(latent, stage1[:, :N_QKV]))
                self.assertTrue(
                    torch.equal(attn._merged_stage1_gate, stage1[:, N_QKV:][:, :N_G])
                )
                kw = attn.indexer.__dict__.pop("_merged_stage1_kw", None)
                self.assertEqual(kw is not None, indexer_takes_kw)
                if kw is not None:
                    self.assertTrue(
                        torch.equal(kw[0], stage1[:, N_QKV + N_G :][:, :N_K])
                    )
                    self.assertTrue(torch.equal(kw[1], stage1[:, -N_W:]))

    def test_a_misshaped_precomputed_stage1_is_rejected(self):
        attn = _attention()
        _prepare(attn, monokernel=True)
        attn.__dict__["_precomputed_stage1"] = torch.zeros(3, N_QKV + N_G)
        with self.assertRaisesRegex(RuntimeError, "expected"):
            attn.prepare_qkv_latent(torch.zeros(3, HIDDEN), SimpleNamespace())

    def test_a_layer_without_the_merge_takes_the_plain_projection(self):
        """No output gate (so no merged weights): no AttributeError, the base
        projection runs; a plugin Stage-1 output there is an error, not ignored."""
        attn = _attention(use_output_gate=False)
        _prepare(attn, monokernel=True)
        self.assertIsNone(attn._merged_stage1_w)
        hidden = torch.zeros(3, HIDDEN, dtype=torch.bfloat16)
        with patch.object(
            DeepseekV2AttentionMLA, "prepare_qkv_latent", return_value="base"
        ):
            self.assertEqual(attn.prepare_qkv_latent(hidden, None), "base")
            attn.__dict__["_precomputed_stage1"] = torch.zeros(3, 1)
            with self.assertRaisesRegex(RuntimeError, "merged Stage-1 weights"):
                attn.prepare_qkv_latent(hidden, None)


if __name__ == "__main__":
    unittest.main()
