# SPDX-License-Identifier: Apache-2.0
"""Optional gfx950 index scoring for the MiniMax M3.1 prefill and linear verify steps."""

import functools
import logging

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
    decode_topk_uses_jit,
    select_decode_topk,
)


def _index_pages(cache: Nvfp4Cache) -> torch.Tensor:
    # MiniMaxM3Nvfp4IndexKPool packs 8192 code bytes and 1024 scale
    # bytes consecutively. The library accepts a view of the whole page.
    codes, scales = cache.payload, cache.scales
    assert codes.stride() == (9216, 64, 1)
    assert scales.stride() == (9216, 8, 1)
    assert scales.data_ptr() == codes.data_ptr() + 8192
    return codes.as_strided((codes.shape[0], 128, 72), (9216, 72, 1))


def _page_table(req_to_token, request_ids, max_seqlen):
    slots = req_to_token[request_ids.long(), :max_seqlen:128]
    return torch.div(slots, 128, rounding_mode="floor").to(torch.int32).contiguous()


_PREFILL_OP = "indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16"
_REFERENCE_OP = "indexer.minimax_m31.nvfp4.d128_p128_top16.reference"
# Scores of 4 heads x 8192 rows at 1M tokens take 1 GiB.
_MAX_PREFILL_SCORE_BYTES = 2 << 30
_PREFILL_SCORES: dict[torch.device, torch.Tensor] = {}


def prefill_scores_fit(num_heads: int, num_rows: int, max_seq_len: int) -> bool:
    """Whether the score workspace of a prompt chunk stays under the memory bound."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op

    width = require_op(_REFERENCE_OP).score_width(max_seq_len)
    return num_heads * num_rows * width * 4 <= _MAX_PREFILL_SCORE_BYTES


def warm_up_prefill_indexer(device: torch.device, num_heads: int) -> None:
    """Compile every variant before serving, not at the first long prompt."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op

    require_op(_PREFILL_OP).warm_up(device, num_heads)


def _prefill_score_buffer(shape: tuple[int, int, int], device: torch.device):
    # A cached plan outlives its step, so the plans of a device share one workspace: the
    # layers write and read it in stream order. A captured graph owns its memory instead.
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=torch.float32, device=device)
    numel = shape[0] * shape[1] * shape[2]
    buf = _PREFILL_SCORES.get(device)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.float32, device=device)
        _PREFILL_SCORES[device] = buf
    return buf[:numel].view(shape)


@functools.cache
def _report_fp8_dispatch():
    logging.getLogger(__name__).info("M3.1 consuming FP8 prefill index queries and NVFP4 pages")


class AmdFp8VerifyIndexer:
    """Share the request page table and score workspace across sparse layers.

    The external scorer rounds both inputs to E4M3. Positive global scales
    cancel in the ranking. The main attention still reads the original KV.
    """

    def __init__(self, req_to_token, request_ids, seq_lens, draft_rows, max_seqlen):
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        score_width = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.reference").score_width

        self.draft_rows = draft_rows
        self.max_seqlen = max_seqlen
        self.final_lens = (
            seq_lens[draft_rows - 1 :: draft_rows].to(torch.int32).contiguous()
        )
        # Read only the first token of each page. These must be device ops
        # inside graph capture, since requests and lengths change on replay.
        self.table = _page_table(req_to_token, request_ids, max_seqlen)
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
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        _op_mod = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode")
        nvfp4_index_score_rows = _op_mod.nvfp4_index_score_rows
        nvfp4_index_score_top16 = _op_mod.nvfp4_index_score_top16

        pages = _index_pages(cache)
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


class AmdFp8PrefillIndexer:
    """Compute the causal page counts once per ragged prompt chunk.

    ``num_heads`` index heads share the one index-K head; each selects for its own KV head.
    """

    def __init__(
        self,
        req_to_token,
        request_ids,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        num_rows,
        max_query_len,
        max_seq_len,
        num_heads=1,
    ):
        self.num_heads = num_heads
        self.table = _page_table(req_to_token, request_ids, max_seq_len)
        self.cu_seqlens = cu_seqlens.contiguous()
        self.seq_lens = seq_lens.contiguous()
        self.max_query_len = max_query_len
        self.max_seq_len = max_seq_len

        # A row sees its request's cached prefix and this chunk up to
        # and including itself. Empty requests have no query rows.
        rows = torch.arange(num_rows, device=req_to_token.device, dtype=torch.int32)
        req = torch.searchsorted(self.cu_seqlens[1:], rows, right=True)
        positions = rows + (prefix_lens - self.cu_seqlens[:-1])[req]
        self.num_valid_pages = (positions + 128) // 128
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        width = require_op(_REFERENCE_OP).score_width(max_seq_len)
        self.score = (
            _prefill_score_buffer((num_heads, num_rows, width), req_to_token.device)
            if num_rows > 0
            else None
        )

    def __call__(
        self, q: torch.Tensor, cache: Nvfp4Cache, init_blocks: int, local_blocks: int
    ) -> torch.Tensor:
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        index_prefill_top16 = require_op(_PREFILL_OP).index_prefill_top16

        _report_fp8_dispatch()
        # Return logical ids for the native sparse attention.
        out = torch.empty(
            (self.num_heads, q.size(0), 16), dtype=torch.int32, device=q.device
        )
        q_fp8 = q.to(torch.float8_e4m3fn).contiguous()
        return index_prefill_top16(
            q_fp8,
            _index_pages(cache),
            self.table,
            self.cu_seqlens,
            self.seq_lens,
            init_blocks,
            local_blocks,
            out,
            max_query_len=self.max_query_len,
            max_seq_len=self.max_seq_len,
            num_valid_pages=self.num_valid_pages,
            score=self.score,
        )
