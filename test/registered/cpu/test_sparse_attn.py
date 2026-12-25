import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")


def _ref_sparse_attention(q, swa_cache, extra_cache, swa_slots, extra_slots, attn_sink, scaling):
    # q: [T, H, D], cache: [N, D]
    T, H, D = q.shape
    qf = q.float()
    swa_f = swa_cache.float()
    extra_f = extra_cache.float()
    sink_f = attn_sink.float()
    out = torch.zeros_like(qf)

    for t in range(T):
        s_slots = swa_slots[t]
        e_slots = extra_slots[t]
        s_valid = s_slots[s_slots >= 0]
        e_valid = e_slots[e_slots >= 0]
        kv_list = []
        if s_valid.numel() > 0:
            kv_list.append(swa_f[s_valid])
        if e_valid.numel() > 0:
            kv_list.append(extra_f[e_valid])
        if not kv_list:
            continue
        kv = torch.cat(kv_list, dim=0)  # [M, D]
        logits = torch.matmul(qf[t], kv.t()) * scaling  # [H, M]
        logits_with_sink = torch.cat([logits, sink_f.unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits_with_sink, dim=-1)[:, :-1]
        out[t] = torch.matmul(probs, kv)
    return out.to(q.dtype)


class TestSparseAttentionCPU(CustomTestCase):
    def test_sparse_attention_bf16(self):
        torch.manual_seed(0)
        T, H, D = 4, 8, 128
        N_swa, N_extra = 32, 32
        W, K_sp = 6, 4
        q = torch.randn(T, H, D, dtype=torch.bfloat16)
        swa_cache = torch.randn(N_swa, D, dtype=torch.bfloat16)
        extra_cache = torch.randn(N_extra, D, dtype=torch.bfloat16)
        swa_slots = torch.randint(0, N_swa, (T, W), dtype=torch.long)
        swa_slots[0, -2:] = -1
        extra_slots = torch.randint(0, N_extra, (T, K_sp), dtype=torch.long)
        extra_slots[1, :] = -1
        attn_sink = torch.randn(H, dtype=torch.float32)
        scaling = D**-0.5

        out = torch.ops.sgl_kernel.sparse_attention_cpu(
            q, swa_cache, extra_cache, swa_slots, extra_slots, attn_sink, scaling
        )
        ref = _ref_sparse_attention(
            q, swa_cache, extra_cache, swa_slots, extra_slots, attn_sink, scaling
        )
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_indexer_select_topk_cpu(self):
        torch.manual_seed(1)
        T, L = 3, 256
        scores = torch.randn(T, L, dtype=torch.float32)
        scores[0, 200:] = float("-inf")
        slots = torch.arange(L, dtype=torch.long) * 2
        lengths = torch.tensor([200, 128, 256], dtype=torch.long)

        selected, published = torch.ops.sgl_kernel.indexer_select_topk_cpu(
            scores, slots, lengths, 16, None, 32, 4
        )
        self.assertEqual(selected.shape, (T, 16))
        self.assertEqual(published.shape, (T, 4))
        for t in range(T):
            valid_len = int(lengths[t].item())
            ref_top = torch.topk(scores[t, :valid_len], 16).indices
            ref_slots = set(slots[ref_top].tolist())
            got_slots = set(selected[t].tolist())
            self.assertEqual(got_slots, ref_slots)

        # Consumer layer filtering with published candidate blocks
        selected_c, published_c = torch.ops.sgl_kernel.indexer_select_topk_cpu(
            scores, slots, lengths, 16, published, 32, 0
        )
        self.assertEqual(selected_c.shape, (T, 16))
        self.assertEqual(published_c.numel(), 0)

    def test_fp4_indexer_logits_cpu(self):
        torch.manual_seed(2)
        T, H, L = 3, 8, 40
        page_size = 8
        num_pages = 8
        q = torch.randn(T, H, 128, dtype=torch.bfloat16) * 0.5
        weights = torch.randn(T, H, dtype=torch.float32) * 0.5
        # Build a valid MXFP4 index K cache: 64 bytes E2M1x2 + 4 bytes UE8M0 per token
        cache = torch.zeros(num_pages, page_size * 68, dtype=torch.uint8)
        e2m1_lut = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=torch.float32,
        )
        slots = torch.arange(L, dtype=torch.long)
        k_ref = torch.zeros(L, 128, dtype=torch.float32)
        for j in range(L):
            page, off = j // page_size, j % page_size
            nibbles = torch.randint(0, 16, (128,), dtype=torch.uint8)
            packed = nibbles[0::2] | (nibbles[1::2] << 4)
            scales_u8 = torch.full((4,), 127, dtype=torch.uint8)  # scale = 1.0
            cache[page, off * 64 : (off + 1) * 64] = packed
            cache[page, page_size * 64 + off * 4 : page_size * 64 + (off + 1) * 4] = (
                scales_u8
            )
            k_ref[j] = e2m1_lut[nibbles.long()]

        out = torch.ops.sgl_kernel.fp4_indexer_logits_cpu(
            q, weights, cache, slots, page_size
        )
        dots = torch.einsum("thd,ld->thl", q.float(), k_ref)
        ref = (torch.relu(dots) * weights.unsqueeze(-1)).sum(dim=1)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_empty_batch_and_compile_fake_ops(self):
        from sglang.srt.model_executor.cpu_graph_runner import (
            register_fake_ops,
            register_inductor_fallback_ops,
        )

        register_fake_ops(1)
        register_inductor_fallback_ops()

        q_empty = torch.empty(0, 4, 128, dtype=torch.bfloat16)
        cache_bf16 = torch.randn(8, 128, dtype=torch.bfloat16)
        slots_empty = torch.empty(0, 4, dtype=torch.long)
        sink = torch.zeros(4, dtype=torch.float32)
        out_empty = torch.ops.sgl_kernel.sparse_attention_cpu(
            q_empty, cache_bf16, cache_bf16, slots_empty, slots_empty, sink, 128**-0.5
        )
        self.assertEqual(out_empty.shape, q_empty.shape)

        @torch.compile(fullgraph=True)
        def compiled_ops(q, cache_bf16, s_slots, e_slots, sink, q_idx, w_idx, k_cache, idx_slots, lengths):
            attn_out = torch.ops.sgl_kernel.sparse_attention_cpu(
                q, cache_bf16, cache_bf16, s_slots, e_slots, sink, 128**-0.5
            )
            scores = torch.ops.sgl_kernel.fp4_indexer_logits_cpu(
                q_idx, w_idx, k_cache, idx_slots, 8
            )
            sel, pub = torch.ops.sgl_kernel.indexer_select_topk_cpu(
                scores, idx_slots, lengths, 4, None, 8, 2
            )
            return attn_out, scores, sel, pub

        q = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        s_slots = torch.zeros(2, 4, dtype=torch.long)
        e_slots = torch.zeros(2, 2, dtype=torch.long)
        q_idx = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        w_idx = torch.randn(2, 4, dtype=torch.float32)
        k_cache = torch.zeros(4, 8 * 68, dtype=torch.uint8)
        idx_slots = torch.arange(16, dtype=torch.long)
        lengths = torch.tensor([16, 12], dtype=torch.long)
        attn_out, scores, sel, pub = compiled_ops(
            q, cache_bf16, s_slots, e_slots, sink, q_idx, w_idx, k_cache, idx_slots, lengths
        )
        self.assertEqual(attn_out.shape, q.shape)
        self.assertEqual(scores.shape, (2, 16))
        self.assertEqual(sel.shape, (2, 4))
        self.assertEqual(pub.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
