# SPDX-License-Identifier: Apache-2.0
"""Optional gfx950 index scoring for the MiniMax M3.1 linear verify funnel."""

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
    decode_topk_uses_jit,
    select_decode_topk,
)


class AmdFp8VerifyIndexer:
    """Share the request page table and score workspace across sparse layers.

    The external scorer rounds both inputs to E4M3. Positive global scales
    cancel in the ranking. The main attention still reads the original KV.
    """

    def __init__(self, req_to_token, request_ids, seq_lens, draft_rows, max_seqlen):
        from amd_kernels.indexer.indexer_nvfp4_d128_p128_top16.reference import (
            score_width,
        )

        self.draft_rows = draft_rows
        self.max_seqlen = max_seqlen
        self.final_lens = (
            seq_lens[draft_rows - 1 :: draft_rows].to(torch.int32).contiguous()
        )
        # Read only the first token of each page. These must be device ops
        # inside graph capture, since requests and lengths change on replay.
        slots = req_to_token[request_ids.long(), :max_seqlen:128]
        self.table = (
            torch.div(slots, 128, rounding_mode="floor").to(torch.int32).contiguous()
        )
        self.score = torch.empty(
            (1, seq_lens.numel(), score_width(max_seqlen)),
            dtype=torch.float32,
            device=req_to_token.device,
        )

    def __call__(
        self,
        q: torch.Tensor,
        cache: Nvfp4Cache,
        seq_lens: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
    ) -> torch.Tensor:
        from amd_kernels.indexer.indexer_nvfp4_d128_p128_top16.score_decode import (
            nvfp4_index_score_rows,
            nvfp4_index_score_top16,
        )

        # MiniMaxM3Nvfp4IndexKPool packs 8192 payload bytes and 1024
        # scale bytes consecutively in one slab row. No interleaving.
        codes, scales = cache.payload, cache.scales
        assert codes.stride() == (9216, 64, 1)
        assert scales.stride() == (9216, 8, 1)
        assert scales.data_ptr() == codes.data_ptr() + 8192
        pages = codes.as_strided((codes.shape[0], 128, 72), (9216, 72, 1))
        query = q.to(torch.float8_e4m3fn).contiguous()
        if self.max_seqlen <= 8192 * 128:
            out = torch.empty((1, q.shape[0], 16), dtype=torch.int32, device=q.device)
            nvfp4_index_score_top16(
                query,
                pages,
                self.table,
                self.final_lens,
                init_blocks,
                local_blocks,
                out,
                query_len=self.draft_rows,
                max_seq_len=self.max_seqlen,
                score=self.score,
            )
            return out

        # The external selector encodes 13-bit block ids. A captured
        # 1M-token context includes additional decode allocation slots.
        # Keep the entire bound and use SGLang's 16K-block selector.
        nvfp4_index_score_rows(
            query,
            pages,
            self.score,
            self.table,
            self.final_lens,
            init_blocks,
            local_blocks,
            query_len=self.draft_rows,
            max_seq_len=self.max_seqlen,
        )
        return select_decode_topk(
            score=self.score,
            seq_lens=seq_lens,
            block_size=128,
            topk=16,
            use_jit_topk=decode_topk_uses_jit(self.score.size(-1), 16),
        )
