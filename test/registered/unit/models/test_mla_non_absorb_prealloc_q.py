"""Unit tests for MLA non-absorb q_all preallocation in forward_absorb_prepare/core."""

import unittest
from unittest.mock import patch

import pytest
import torch

from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-unit-1", runner_config="1-gpu-small")


class _DummyForwardMode:
    def is_decode_or_idle(self):
        return False

    def is_target_verify(self):
        return False

    def is_extend(self):
        return True


class _DummyForwardBatch:
    forward_mode = _DummyForwardMode()


class _FakeMlaLayer(DeepseekMLAForwardMixin):
    def __init__(
        self, *, h=16, d_nope=128, r=512, d_rope=64, q_rep=False, backend="triton"
    ):
        self.current_attention_backend = backend
        self.num_local_heads = h
        self.qk_nope_head_dim = d_nope
        self.kv_lora_rank = r
        self.qk_rope_head_dim = d_rope
        self.qk_head_dim = d_nope + d_rope
        self.v_head_dim = 128
        self.q_lora_rank = None
        self.use_dsa = False
        self.use_deep_gemm_bmm = False
        self.dcp_size = 1
        self.alt_stream = None
        self.rotary_emb = None
        self.needs_unfused_mla_qkv = False
        self.next_skip_topk = None
        self._q_rep = q_rep
        self.w_kc = (
            torch.randn(h, d_nope, r, device="cuda", dtype=torch.bfloat16) * 0.02
        )
        self.w_kc_qrep = self.w_kc if q_rep else None
        self.w_vc = (
            torch.randn(h, r, self.v_head_dim, device="cuda", dtype=torch.bfloat16)
            * 0.02
        )
        self._q_proj_w = (
            torch.randn(h * self.qk_head_dim, 256, device="cuda", dtype=torch.bfloat16)
            * 0.02
        )
        self._kv_a_w = (
            torch.randn(r + d_rope, 256, device="cuda", dtype=torch.bfloat16) * 0.02
        )

    def _can_fuse_bmm_into_attention(self, forward_batch):
        return False

    def is_dcp_q_replicate_phase(self, forward_batch):
        return self._q_rep

    def is_dcp_mla_decode_phase(self, forward_batch):
        return False

    def _fuse_rope_for_trtllm_mla(self, forward_batch):
        return False

    def q_proj(self, x):
        return (x @ self._q_proj_w.t(), None)

    def q_b_proj_replicated_forward(self, x):
        return (x @ self._q_proj_w.t()).view(-1, self.num_local_heads, self.qk_head_dim)

    def kv_a_proj_with_mqa(self, x):
        return (x @ self._kv_a_w.t(), None)

    def kv_a_layernorm(self, x):
        return x

    def _split_q_nope_pe(self, q, latent_cache):
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        k_pe = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)
        return q_nope, q_pe, k_pe

    def attn_mqa(self, q, k, k_nope, forward_batch, **kwargs):
        # Deterministic attention contraction consuming full [T, H, 576] q & k
        scores = (q * k).sum(dim=-1, keepdim=True) * (1.0 / 576.0)
        return (
            (scores * k_nope)
            .expand(-1, self.num_local_heads, self.kv_lora_rank)
            .contiguous()
        )

    def project_mla_values(self, attn_output, zero_allocator):
        return (
            torch.bmm(attn_output.transpose(0, 1), self.w_vc)
            .transpose(0, 1)
            .flatten(1, 2)
        )

    def o_proj(self, x):
        return (x, None)


def _noop_prepare_kv(_self, _fb, k_nope, k_pe, defer_materialization=False):
    return k_nope, k_pe


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMlaNonAbsorbPreallocQ(unittest.TestCase):
    @patch(
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.prepare_kv_for_attention",
        new=_noop_prepare_kv,
    )
    def test_prepare_and_core_end_to_end_parity_and_zero_tokens(self):
        torch.manual_seed(42)
        fb = _DummyForwardBatch()
        for q_rep in (False, True):
            layer = _FakeMlaLayer(h=16, q_rep=q_rep)
            for t in (0, 1, 129, 512):
                x = torch.randn(t, 256, device="cuda", dtype=torch.bfloat16)
                pos = torch.arange(t, device="cuda", dtype=torch.int64)
                state = layer.forward_absorb_prepare(pos, x, fb, zero_allocator=None)
                self.assertIsNone(state[0])  # q_pe packed into q_all
                self.assertEqual(state[2].shape, (t, 16, 576))
                out = layer.forward_absorb_core(*state)

                # Reference calculation without prealloc/early-pack
                q = (x @ layer._q_proj_w.t()).view(t, 16, 192)
                lat = x @ layer._kv_a_w.t()
                q_nope, q_pe = q.split([128, 64], dim=-1)
                k_nope = lat[..., :512].unsqueeze(1)
                k_pe = lat[..., 512:].unsqueeze(1)
                q_nope_ref = torch.bmm(q_nope.transpose(0, 1), layer.w_kc).transpose(
                    0, 1
                )
                out_ref = layer.forward_absorb_core(
                    q_pe, k_pe, q_nope_ref, k_nope, fb, None, pos, None, None
                )
                self.assertTrue(
                    torch.equal(out_ref, out), f"Mismatch at T={t}, q_rep={q_rep}"
                )

    @patch(
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.prepare_kv_for_attention",
        new=_noop_prepare_kv,
    )
    def test_peak_hbm_savings_when_inner_state_held_across_core(self):
        torch.manual_seed(7)
        t, h = 2048, 128
        fb = _DummyForwardBatch()
        layer = _FakeMlaLayer(h=h)
        x = torch.randn(t, 256, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(t, device="cuda", dtype=torch.int64)

        # Patched flow (matches DeepseekV2AttentionMLA.forward_absorb holding inner_state)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        inner_state = layer.forward_absorb_prepare(pos, x, fb, zero_allocator=None)
        out_cand = layer.forward_absorb_core(*inner_state)
        peak_cand = torch.cuda.max_memory_allocated()
        del inner_state

        # Unpatched reference flow holding (q_pe, k_pe, q_nope_out, ...) across forward_absorb_core
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        q = (x @ layer._q_proj_w.t()).view(t, h, 192)
        lat = x @ layer._kv_a_w.t()
        q_nope, q_pe = q.split([128, 64], dim=-1)
        k_nope = lat[..., :512].unsqueeze(1)
        k_pe = lat[..., 512:].unsqueeze(1)
        del q, lat
        q_nope_ref = torch.bmm(q_nope.transpose(0, 1), layer.w_kc).transpose(0, 1)
        del q_nope
        ref_state = (q_pe, k_pe, q_nope_ref, k_nope, fb, None, pos, None, None)
        out_ref = layer.forward_absorb_core(*ref_state)
        peak_ref = torch.cuda.max_memory_allocated()
        del ref_state

        self.assertTrue(torch.equal(out_ref, out_cand))
        # At T=2048, H=128: q_nope_out alone is 2048*128*512*2 = 256 MiB
        self.assertGreaterEqual(peak_ref - peak_cand, t * h * 512 * 2)


if __name__ == "__main__":
    unittest.main()
