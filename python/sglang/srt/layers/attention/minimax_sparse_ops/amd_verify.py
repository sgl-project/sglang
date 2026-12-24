# SPDX-License-Identifier: Apache-2.0
"""Optional gfx950 index scoring for the MiniMax M3.1 prefill and linear verify steps."""

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

_INDEX_OPS = "indexer.minimax_m31.nvfp4.d128_p128_top16"


def _index_op(name: str):
    from sglang.kernels.plugin_kernels.amd.ops import require_op

    return require_op(f"{_INDEX_OPS}.{name}")


def _index_pages(cache: Nvfp4Cache) -> torch.Tensor:
    # MiniMaxM3Nvfp4IndexKPool packs 8192 code bytes and 1024 scale
    # bytes consecutively. The library accepts a view of the whole page.
    codes, scales = cache.payload, cache.scales
    if not (
        codes.dtype == scales.dtype == torch.uint8
        and codes.stride() == (9216, 64, 1)
        and scales.stride() == (9216, 8, 1)
        and codes.shape[1:] == (128, 64)
        and scales.shape == (codes.size(0), 128, 8)
        and codes.device == scales.device
        and scales.data_ptr() == codes.data_ptr() + 8192
    ):
        raise ValueError(
            "Expected contiguous NVFP4 index pages with 9216 bytes per page"
        )
    return codes.as_strided((codes.shape[0], 128, 72), (9216, 72, 1))


def _page_table(req_to_token, request_ids, max_seqlen):
    slots = req_to_token[request_ids.long(), :max_seqlen:128]
    return torch.div(slots, 128, rounding_mode="floor").to(torch.int32).contiguous()


class AmdFp8PrefillIndexer:
    """Compute the causal page counts once per ragged prompt chunk."""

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
    ):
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
        indexer = _index_op("prefill_top16")
        self.select = indexer.index_prefill_top16
        width = indexer.score_width(max_seq_len)
        self.score = torch.empty(
            (1, num_rows, width), dtype=torch.float32, device=req_to_token.device
        )

    def __call__(
        self, q: torch.Tensor, cache: Nvfp4Cache, init_blocks: int, local_blocks: int
    ) -> torch.Tensor:
        out = torch.empty((1, q.size(0), 16), dtype=torch.int32, device=q.device)
        return self.select(
            q.to(torch.float8_e4m3fn).contiguous(),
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
