"""Kimi-K3.1 merged MLA front (--enable-amd-monokernel on gfx950): weight layout,
the gate, and the precomputed Stage-1 hand-off."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.models.kimi_k3 as kimi_k3
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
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
    k_gate_weight = torch.empty(0)

    @staticmethod
    def applies(*_):
        return True


def _attention() -> KimiK3MLAAttention:
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        num_attention_heads=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=32,
        kv_lora_rank=12,
        rms_norm_eps=1e-6,
        max_position_embeddings=16,
        dtype=torch.bfloat16,
        mla_use_output_gate=True,
    )
    with published_topology(device="cpu") as server:
        initialize_dp_attention_flags(server)
        attn = KimiK3MLAAttention(config, layer_idx=0).bfloat16()
    attn.use_dsa = True
    for seed, proj in enumerate((attn.fused_qkv_a_proj_with_mqa, attn.g_proj)):
        with torch.no_grad():
            proj.weight.normal_(generator=torch.Generator().manual_seed(seed))
    attn.indexer = torch.nn.Module()
    attn.indexer.wk = _Linear(N_K, 2)
    attn.indexer.weights_proj = _Linear(N_W, 3)
    attn.indexer.rocm_nope_prologue = _Prologue()
    attn.indexer.ssmax_scaling_s = None
    attn.indexer.use_gfx950_fused_indexer = False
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


def _run(attn, stage1, *, verify=True):
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY if verify else ForwardMode.EXTEND
    )
    attn.__dict__["_precomputed_stage1"] = stage1
    with patch.object(kimi_k3, "is_in_breakable_cuda_graph", return_value=False):
        return attn.forward_pre_o_proj(
            positions=None,
            hidden_states=stage1,
            forward_batch=batch,
            zero_allocator=None,
        )


class TestKimiK3MergedMLAFront(CustomTestCase):
    def test_weights_stay_separate_without_the_monokernel(self):
        attn = _attention()
        before = [linear.weight.data_ptr() for linear in _linears(attn)]
        _prepare(attn, monokernel=False)
        self.assertIsNone(attn._merged_stage1_w)
        self.assertEqual(
            [linear.weight.data_ptr() for linear in _linears(attn)], before
        )

    def test_each_weight_becomes_a_row_slice_of_one_buffer(self):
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

    def test_no_merge_without_the_rocm_indexer_or_bf16(self):
        attn = _attention()
        attn.indexer.use_gfx950_fused_indexer = True
        _prepare(attn, monokernel=True)
        self.assertIsNone(attn._merged_stage1_w)
        attn = _attention()
        attn.indexer.rocm_nope_prologue.k_gate_weight = None
        _prepare(attn, monokernel=True)
        self.assertIsNone(attn._merged_stage1_w)
        attn = _attention()
        attn.g_proj.float()
        _prepare(attn, monokernel=True)
        self.assertIsNone(attn._merged_stage1_w)

    def test_precomputed_projections_are_scoped_to_one_call(self):
        attn = _attention()
        _prepare(attn, monokernel=True)
        dims = attn._merged_stage1_dims
        buf = torch.randn(4, sum(dims) + 16, dtype=torch.bfloat16)
        stage1 = buf[:, : sum(dims)]
        qkv, gate, key, weights = stage1.split(dims, -1)

        def attend(positions, hidden_states, forward_batch, zero_allocator):
            self.assertTrue(
                torch.equal(attn.prepare_qkv_latent(hidden_states, forward_batch), qkv)
            )
            self.assertTrue(torch.equal(attn._compute_output_gate(hidden_states), gate))
            pre = attn.indexer.__dict__["_mono_pre"]
            self.assertEqual(set(pre), {"k", "w"})
            self.assertTrue(torch.equal(pre["k"], key))
            self.assertTrue(torch.equal(pre["w"], weights))
            self.assertTrue(pre["w"].is_contiguous())
            attn._pre_o_proj_out = gate

        with patch.object(DeepseekV2AttentionMLA, "forward", side_effect=attend):
            self.assertIs(_run(attn, stage1), gate)
        self.assertIsNone(attn._stage1_parts)
        self.assertNotIn("_mono_pre", attn.indexer.__dict__)
        with patch.object(
            DeepseekV2AttentionMLA, "prepare_qkv_latent", return_value="base"
        ):
            self.assertEqual(attn.prepare_qkv_latent(None, None), "base")

    def test_failed_forward_clears_partial_inputs(self):
        attn = _attention()
        _prepare(attn, monokernel=True)
        stage1 = torch.zeros(2, sum(attn._merged_stage1_dims), dtype=torch.bfloat16)
        with patch.object(
            DeepseekV2AttentionMLA, "forward", side_effect=RuntimeError("early exit")
        ):
            with self.assertRaisesRegex(RuntimeError, "early exit"):
                _run(attn, stage1)
        self.assertIsNone(attn._stage1_parts)
        self.assertIsNone(attn._gate_hidden_states)
        self.assertFalse(attn._return_pre_o_proj)
        self.assertNotIn("_mono_pre", attn.indexer.__dict__)

    def test_incompatible_inputs_never_reach_the_regular_projection(self):
        attn = _attention()
        _prepare(attn, monokernel=True)
        s = torch.zeros(3, sum(attn._merged_stage1_dims), dtype=torch.bfloat16)
        for inp, verify in [(s.float(), True), (s[:, 1:], True), (s, False)]:
            with self.assertRaisesRegex(ValueError, "Stage 1"):
                _run(attn, inp, verify=verify)
            self.assertNotIn("_precomputed_stage1", attn.__dict__)
            self.assertIsNone(attn._stage1_parts)


if __name__ == "__main__":
    unittest.main()
