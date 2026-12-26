import unittest
from types import SimpleNamespace
from typing import Optional

import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available(), "draft_extend_set_metadata runs on CUDA"
)
class TestEagerDraftExtendMetadata(CustomTestCase):
    def _make_backend(
        self,
        *,
        req_to_token: torch.Tensor,
        page_size: int,
        use_swa: bool,
        full_to_swa: Optional[torch.Tensor],
        num_draft_tokens: int,
    ) -> FlashAttentionBackend:
        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.device = req_to_token.device
        backend.page_size = page_size
        backend.max_kv_len = req_to_token.shape[1]
        backend.speculative_num_draft_tokens = num_draft_tokens
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        backend.req_to_token = req_to_token
        backend.use_sliding_window_kv_pool = use_swa
        backend.token_to_kv_pool = SimpleNamespace(
            full_to_swa_index_mapping=full_to_swa
        )
        backend.runner_ids = SimpleNamespace(is_translating=False)
        backend._kv_shard_pool = None
        backend.is_prefill_aware_swa = False
        backend._draft_kv_ring = None
        backend._use_mla_dcp = lambda: False
        return backend

    def test_fused_eager_draft_extend_matches_reference(self):
        device = "cuda"
        num_draft_tokens = 4
        batch_size = 4
        max_kv_len = 256
        num_reqs = 8

        for page_size in (1, 16):
            for use_swa in (False, True):
                for pass_cpu_lens in (False, True):
                    with self.subTest(
                        page_size=page_size,
                        use_swa=use_swa,
                        pass_cpu_lens=pass_cpu_lens,
                    ):
                        total_slots = num_reqs * max_kv_len
                        req_to_token = torch.arange(
                            total_slots, dtype=torch.int32, device=device
                        ).reshape(num_reqs, max_kv_len)
                        full_to_swa = (
                            torch.arange(total_slots, dtype=torch.int64, device=device)
                            .flip(0)
                            .contiguous()
                            if use_swa
                            else None
                        )
                        if full_to_swa is not None and page_size > 1:
                            # Align SWA slots to page boundaries as SWAKVPool does.
                            page_perm = torch.arange(
                                total_slots // page_size,
                                dtype=torch.int64,
                                device=device,
                            ).flip(0)
                            full_to_swa = (
                                page_perm.repeat_interleave(page_size) * page_size
                                + torch.arange(
                                    page_size, dtype=torch.int64, device=device
                                ).repeat(total_slots // page_size)
                            ).contiguous()

                        req_pool_indices = torch.tensor(
                            [3, 1, 6, 2], dtype=torch.int64, device=device
                        )
                        seq_lens = torch.tensor(
                            [17, 64, 5, 100], dtype=torch.int32, device=device
                        )
                        extend_seq_lens = torch.full(
                            (batch_size,),
                            num_draft_tokens,
                            dtype=torch.int32,
                            device=device,
                        )
                        out_cache_loc = torch.cat(
                            [
                                req_to_token[
                                    int(r), int(s) - num_draft_tokens : int(s)
                                ].to(torch.int64)
                                for r, s in zip(req_pool_indices, seq_lens)
                            ]
                        )

                        backend = self._make_backend(
                            req_to_token=req_to_token,
                            page_size=page_size,
                            use_swa=use_swa,
                            full_to_swa=full_to_swa,
                            num_draft_tokens=num_draft_tokens,
                        )
                        forward_batch = SimpleNamespace(
                            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                            batch_size=batch_size,
                            seq_lens=seq_lens,
                            seq_lens_cpu=seq_lens.cpu() if pass_cpu_lens else None,
                            extend_seq_lens=extend_seq_lens,
                            extend_seq_lens_cpu=(
                                [num_draft_tokens] * batch_size
                                if pass_cpu_lens
                                else None
                            ),
                            req_pool_indices=req_pool_indices,
                            out_cache_loc=out_cache_loc,
                            encoder_lens=None,
                        )

                        backend.init_forward_metadata(forward_batch)
                        meta = backend.forward_metadata

                        expected_max_k = (
                            int(seq_lens.max().item()) if pass_cpu_lens else max_kv_len
                        )
                        expected_pages = (expected_max_k + page_size - 1) // page_size
                        self.assertEqual(meta.max_seq_len_k, expected_max_k)
                        self.assertEqual(meta.max_seq_len_q, num_draft_tokens)
                        self.assertEqual(
                            meta.page_table.shape, (batch_size, expected_pages)
                        )
                        self.assertEqual(meta.page_table.dtype, torch.int32)
                        torch.testing.assert_close(meta.cache_seqlens_int32, seq_lens)

                        expected_cu_k = torch.nn.functional.pad(
                            torch.cumsum(seq_lens, dim=0, dtype=torch.int32), (1, 0)
                        )
                        expected_cu_q = torch.nn.functional.pad(
                            torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32),
                            (1, 0),
                        )
                        torch.testing.assert_close(meta.cu_seqlens_k, expected_cu_k)
                        torch.testing.assert_close(meta.cu_seqlens_q, expected_cu_q)

                        for row_idx in range(batch_size):
                            live_len = int(seq_lens[row_idx].item())
                            live_pages = (live_len + page_size - 1) // page_size
                            pool_row = int(req_pool_indices[row_idx].item())
                            expected_row = (
                                req_to_token[
                                    pool_row, : live_pages * page_size : page_size
                                ]
                                // page_size
                            ).to(torch.int32)
                            torch.testing.assert_close(
                                meta.page_table[row_idx, :live_pages], expected_row
                            )
                            if use_swa:
                                expected_swa_row = (
                                    full_to_swa[
                                        req_to_token[
                                            pool_row,
                                            : live_pages * page_size : page_size,
                                        ]
                                    ]
                                    // page_size
                                ).to(torch.int32)
                                torch.testing.assert_close(
                                    meta.swa_page_table[row_idx, :live_pages],
                                    expected_swa_row,
                                )

                        if use_swa:
                            torch.testing.assert_close(
                                meta.swa_out_cache_loc, full_to_swa[out_cache_loc]
                            )
                        else:
                            self.assertIsNone(meta.swa_page_table)
                            self.assertIsNone(meta.swa_out_cache_loc)


if __name__ == "__main__":
    unittest.main()
