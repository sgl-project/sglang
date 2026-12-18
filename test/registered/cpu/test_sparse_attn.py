import unittest

import torch

from sglang.test.test_utils import CustomTestCase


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


if __name__ == "__main__":
    unittest.main()
