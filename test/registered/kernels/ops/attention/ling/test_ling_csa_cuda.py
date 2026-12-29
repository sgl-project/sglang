import unittest

import torch

from sglang.srt.configs.ling import LingSparseConfig
from sglang.srt.layers.attention.ling import csa_attention as attn
from sglang.srt.layers.attention.ling import csa_indexer as indexer
from sglang.srt.layers.attention.ling import csa_ops as ops
from sglang.srt.layers.attention.ling.csa_metadata import LingCSAIndexerMetadata
from sglang.srt.layers.attention.ling.csa_pending import LingCSAPendingCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
    "requires Hopper or Blackwell",
)
class TestLingCSACuda(CustomTestCase):
    def test_flashmla_sparse_head_padding(self):
        q = torch.randn(4, 24, 576, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(256, 1, 576, device="cuda", dtype=torch.bfloat16)
        slots = torch.full((4, 2176), -1, device="cuda", dtype=torch.int32)
        slots[:, :67] = torch.arange(64, 131, device="cuda")
        scale = 192**-0.5
        actual = attn._flash_sparse(q[..., :512], q[..., 512:], kv, slots, scale)
        keys = kv[64:131, 0].float()
        expected = torch.softmax(q.float() @ keys.T * scale, -1) @ keys[:, :512]
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)

    def test_dense_and_paged_index_scores_and_fused_topk(self):
        from sglang.kernels.ops.attention.ling.csa_mqa import ling_csa_paged_mqa_logits
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        torch.manual_seed(7)
        with torch.device("cuda"):
            buf = torch.zeros((5, 2112), dtype=torch.uint8)
            q = torch.randn(4, 32, 128, dtype=torch.bfloat16)
            q, qs = act_quant(q, 128, "ue8m0")
            k, ks = act_quant(torch.randn(64, 128, dtype=torch.bfloat16), 128, "ue8m0")
            w = qs.squeeze(-1) * torch.randn(4, 32) / 64
            table = torch.tensor([[4, 1, 3, 2]], dtype=torch.int32)
            slots = (table.T * 16 + torch.arange(16)).flatten()
            counts = torch.tensor([0, 15, 17, 63], dtype=torch.int32)
            visible = counts * 4 + torch.arange(4, dtype=torch.int32)
            rows = torch.zeros_like(counts)
            mask = torch.arange(64) < counts[:, None]
            fused = torch.empty((4, 67), dtype=torch.int32)
        ops.store_csa_index_keys(buf, slots, k, ks, slots > 0)
        keys, scales = ops.gather_csa_index_keys(buf, 64, table[0])
        dense = indexer.dense_mqa_logits(q, keys, scales, w, rows, counts)
        paged = ling_csa_paged_mqa_logits(
            q, w, buf, table.repeat(4, 1), counts, compressed_page_size=16
        )
        ref = ((q.float() @ k.float().T).relu() * w[..., None]).sum(1) * ks.flatten()
        for scores in (dense, paged):
            torch.testing.assert_close(scores[mask], ref[mask], atol=0.005, rtol=0.01)
        ordered = torch.empty_like(fused)
        override = get_context().override_server_args
        for det, out in [(False, fused), (True, ordered)]:
            with override(enable_deterministic_inference=det):
                indexer._select_blocks_into(paged, counts, visible, out, 4, table, rows)
        self.assertTrue(torch.equal(ordered.sort().values, fused.sort().values))
        self.assertTrue((ordered[0] == -1).all())
        self.assertEqual(ordered[1, :61].tolist(), list(range(256, 317)))
        self.assertGreaterEqual(ordered[2, 0].item(), 256)
        self.assertEqual(ordered[2, 64:].tolist(), [68, 69, -1])

    def test_verify_cuda_graph_replay_matches_decode(self):
        config = LingSparseConfig(
            4, True, 2048, 32, 64, "rmsnorm", 1e-6, "interleaved", "rope_interleave", 3
        )
        pool = ReqToTokenPool(1, 128, "cuda", False)
        cache = LingCSAPendingCache(config, [0, 1], pool, "cuda")
        tail, ref = cache.pending.values()
        ws = attn.LingCSAVerifyWorkspace.allocate(tail, 6)
        with torch.device("cuda"):
            slots, prefix, accept = torch.tensor([[1], [63], [2]], dtype=torch.int32)
            table = torch.arange(256, dtype=torch.int32).view(2, 128)
            keys, gates = torch.zeros(2, 6, 128, dtype=torch.bfloat16)
            pos = torch.arange(18).view(3, 6)
            bias = torch.arange(4).float()[:, None].expand(4, 128).contiguous()
        mode = ForwardMode.TARGET_VERIFY
        batch = ForwardBatch(mode, 1, None, slots, prefix, None, 63)
        meta = LingCSAIndexerMetadata(batch, config, table, cache.generations, 6, 6)
        vectors = slots, prefix, accept, slots > 0, meta.request_generations

        def verify():
            args = keys, gates, bias, pos, meta, tail, table, 4
            staged = ops.prepare_verify_blocks(*args, ws)
            return staged, ops.update_verify_pending(ws, tail, bias, table, *vectors)

        cache.on_disagg_decode_commit(slot=1, seq_len=63, is_fake_transfer=True)
        verify()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            staged, done = verify()
        cache.on_disagg_decode_commit(slot=1, seq_len=63, is_fake_transfer=True)
        for start, length in [(63, 2), (65, 4)]:
            prefix.fill_(start)
            accept.fill_(length)
            pos.add_(start)
            keys.copy_(pos[0, :, None] % 7 + 1)
            gates.copy_(pos[1, :, None] % 3)
            graph.replay()
            self.assertEqual(done.active_mask.tolist(), [True, False])
            for i in range(length):
                prefix.fill_(start + i)
                row = slice(i, i + 1)
                args = keys[row], gates[row], bias, pos[:, row], meta, ref, table, 4
                step = ops.update_decode_pending(*args)
                if step.active_mask.item():
                    for b in (staged, done):
                        self.assertTrue(torch.equal(b.raw_key[:1], step.raw_key))
                        anchors = b.rope_positions[:, :1]
                        torch.testing.assert_close(anchors, step.rope_positions)
                        torch.testing.assert_close(b.token_slots[:1], step.token_slots)
            self.assertTrue(torch.equal(tail.expected_prefix, ref.expected_prefix))
            self.assertTrue(torch.equal(tail.valid_count, ref.valid_count))
            self.assertTrue(torch.equal(tail.raw_key[1, 0], ref.raw_key[1, 0]))
            self.assertTrue(torch.equal(tail.raw_gate[1, 0], ref.raw_gate[1, 0]))


if __name__ == "__main__":
    unittest.main()
