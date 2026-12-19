import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.layers.attention.local_attention import (
    LocalAttentionMetadataBuilder,
    make_local_attention_virtual_batches,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestLocalAttentionDecodeCudaGraph(unittest.TestCase):
    def _builder(self, page_size, chunk=32, width=1024):
        return LocalAttentionMetadataBuilder(
            attention_chunk_size=chunk,
            page_size=page_size,
            req_to_token_row_width=width,
            device=torch.device("cuda"),
            swa_translate=None,
        )

    def _metadata(self, seqlens, page_table, bs):
        return SimpleNamespace(
            cache_seqlens_int32=seqlens,
            page_table=page_table,
            local_attn_metadata=SimpleNamespace(
                local_max_query_len=0, local_max_seq_len=0
            ),
        )

    def test_buffer_is_sized_by_batch_not_context_chunks(self):
        for page_size in (1, 16):
            builder = self._builder(page_size)
            buffers = builder.alloc_cuda_graph_buffers(64)
            self.assertEqual(buffers["local_block_table"].shape, (64, 32 // page_size))
            self.assertEqual(buffers["local_seqused_k"].shape, (64,))
            self.assertEqual(buffers["local_query_start_loc"].shape, (65,))

    def test_replay_matches_reference_bitwise(self):
        chunk = 32
        lens = [1, chunk - 1, chunk, chunk + 1, 2 * chunk, 3 * chunk + 17]
        for page_size in (1, 16):
            builder = self._builder(page_size)
            buffers = builder.alloc_cuda_graph_buffers(64)
            for i in range(0, len(lens), 2):
                batch = lens[i : i + 2]
                bs = len(batch)
                seqlens = torch.tensor(batch, dtype=torch.int32, device="cuda")
                # Distinct random physical page ids, so any offset bug is visible.
                table = torch.randint(
                    1, 1_000_000, (bs, 128), dtype=torch.int32, device="cuda"
                )
                metadata = self._metadata(seqlens, table, bs)
                builder.update_for_replay(metadata, bs, buffers=buffers)

                ref = make_local_attention_virtual_batches(
                    chunk,
                    np.arange(bs + 1, dtype=np.int64),
                    np.array(batch),
                    table,
                    page_size,
                    preserve_attn_chunk_size=True,
                )
                self.assertTrue(
                    torch.equal(
                        buffers["local_seqused_k"][:bs],
                        torch.tensor(ref[2], dtype=torch.int32, device="cuda"),
                    ),
                    f"page_size={page_size} lens={batch} seqlens_k",
                )
                self.assertTrue(
                    torch.equal(
                        buffers["local_block_table"][:bs], ref[3].to(torch.int32)
                    ),
                    f"page_size={page_size} lens={batch} block_table",
                )
                lam = metadata.local_attn_metadata
                self.assertEqual(lam.local_max_query_len, 1)
                self.assertEqual(
                    lam.local_max_seq_len, min(chunk, builder.req_to_token_row_width)
                )

    def test_zero_batch_is_safe(self):
        builder = self._builder(1)
        buffers = builder.alloc_cuda_graph_buffers(64)
        before = buffers["local_block_table"].clone()
        builder.update_for_replay(self._metadata(None, None, 0), 0, buffers=buffers)
        self.assertTrue(torch.equal(before, buffers["local_block_table"]))

    def test_replay_is_sync_free_and_tolerates_stale_buffer_fill(self):
        builder = self._builder(16, chunk=32, width=1024)
        buffers = builder.alloc_cuda_graph_buffers(8)
        self.assertEqual(
            set(buffers.keys()),
            {"local_query_start_loc", "local_seqused_k", "local_block_table"},
        )
        for buf in buffers.values():
            buf.fill_(7)
        seqlens = torch.tensor([6, 33, 64, 95], dtype=torch.int32, device="cuda")
        table = torch.randint(1, 10_000, (4, 16), dtype=torch.int32, device="cuda")
        metadata = self._metadata(seqlens, table, 4)
        torch.cuda.synchronize()
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            builder.update_for_replay(metadata, 4, buffers=buffers)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
        torch.cuda.synchronize()
        self.assertEqual(buffers["local_query_start_loc"][:5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(buffers["local_query_start_loc"][5:].abs().sum().item(), 0)
        self.assertEqual(buffers["local_seqused_k"][:4].tolist(), [6, 1, 32, 31])
        self.assertEqual(buffers["local_seqused_k"][4:].abs().sum().item(), 0)
        self.assertEqual(buffers["local_block_table"][4:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
